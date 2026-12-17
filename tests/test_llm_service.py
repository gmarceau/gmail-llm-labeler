"""Tests for LLMService: prompts, truncation, parsing and logs around a backend.

The prompt and parsing tests run through a stub backend (tests/helpers/
stub_backend.py); the real backends are pinned against a fake HTTP server by
tests/test_backend_contract.py. The ollama classes at the end pin the native
request the ollama backend builds.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock, patch

import pytest

from email_labeler import ollama_backend as ollama_backend_module
from email_labeler.llm_backend import ChatMessage
from email_labeler.llm_service import LLMCategorizationError, LLMService
from email_labeler.ollama_backend import OllamaBackend, num_ctx
from tests.helpers.env import set_local_env
from tests.helpers.stub_backend import StubBackend

# Test categories for all tests
TEST_CATEGORIES = ["Marketing", "Work", "Personal", "Bills", "Newsletters", "Other"]
TEST_MAX_CONTENT_LENGTH = 2000


_error_log = ""


@pytest.fixture(autouse=True)
def llm_logs_in_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every LLMService built here per-test log files, unless the test
    names its own: LLMService writes a log only when it is given its path."""
    global _error_log
    _error_log = str(tmp_path / "categorization_errors.log")
    original = LLMService.__init__

    def init(self: LLMService, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("llm_log_file", str(tmp_path / "llm_interactions.json"))
        kwargs.setdefault("error_log_file", _error_log)
        original(self, *args, **kwargs)

    monkeypatch.setattr(LLMService, "__init__", init)


def read_error_log() -> List[Dict[str, Any]]:
    """Read the categorization error log for the current test."""
    with open(_error_log) as f:
        return [json.loads(line) for line in f if line.strip()]


def reply(category: str = "Work", explanation: str = "Test") -> str:
    """An answer text as a model would send it."""
    return json.dumps({"category": category, "explanation": explanation})


def service_with(
    answer: str | Exception,
    *,
    model: str = "stub-model",
    categories: List[str] | None = None,
    max_content_length: int = TEST_MAX_CONTENT_LENGTH,
    **kwargs: Any,
) -> Tuple[LLMService, StubBackend]:
    """An LLMService over a stub backend that answers with the given text (or raises)."""
    backend = StubBackend(answer, model=model)
    service = LLMService(
        categories=categories or TEST_CATEGORIES,
        max_content_length=max_content_length,
        backend=backend,
        **kwargs,
    )
    return service, backend


def sent_messages(backend: StubBackend) -> List[ChatMessage]:
    """The messages of the backend's only call."""
    [(messages, _categories)] = backend.calls
    return messages


class TestLLMService:
    """Test cases for LLMService class."""

    def test_ollama_service_builds_its_backend_without_contacting_a_server(self) -> None:
        """Ollama init is pure: no server contact (bead 0km)."""
        with patch("email_labeler.ollama_backend.httpx.get") as get:
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="ollama",
            )

        get.assert_not_called()
        assert isinstance(service.backend, OllamaBackend)
        # No model passed -> the per-service default
        assert service.model == "llama3.1"
        assert service.categories == TEST_CATEGORIES
        assert service.max_content_length == TEST_MAX_CONTENT_LENGTH

    def test_passed_model_wins_over_the_default(self) -> None:
        """The caller's model is kept (bead 3zj: it used to be overwritten with
        the env-knob default)."""
        service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            service="ollama",
            model="qwen2.5:7b",
        )

        assert service.model == "qwen2.5:7b"

    def test_service_name_is_case_insensitive(self) -> None:
        """Legacy capitalized spellings ("Ollama") normalize to the config vocabulary."""
        service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            service="Ollama",
        )

        assert service.service == "ollama"

    def test_unsupported_service_raises(self) -> None:
        """An unknown service name fails fast instead of silently calling a default one."""
        with pytest.raises(ValueError, match="expected one of"):
            LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="UnsupportedService",
            )

    def test_categorize_email_success(self) -> None:
        """Test successful email categorization."""
        service, backend = service_with(reply("Work", "Business meeting notification"))

        category, explanation = service.categorize_email(
            "Meeting tomorrow at 2 PM with the development team."
        )

        assert category == "Work"
        assert explanation == "Business meeting notification"
        [(messages, categories)] = backend.calls
        assert categories == TEST_CATEGORIES
        assert [m["role"] for m in messages] == ["system", "user"]

    def test_categorize_email_truncation(self) -> None:
        """Test email content truncation for long emails."""
        service, backend = service_with(reply("Other"), max_content_length=2000)

        service.categorize_email("A" * 3000)

        # Should contain the smart-truncation marker (keeps beginning + end)
        assert "[middle content truncated]" in sent_messages(backend)[1]["content"]

    def test_categorize_email_invalid_json_response(self) -> None:
        """Non-JSON response with no extractable category fails the
        categorization instead of silently returning 'Other'."""
        service, _ = service_with("Invalid JSON")

        with pytest.raises(LLMCategorizationError, match="Unparseable LLM response"):
            service.categorize_email("Test email content")

        entries = read_error_log()
        assert len(entries) == 1
        assert "Unparseable LLM response" in entries[0]["error"]
        assert "Invalid JSON" in entries[0]["error"]

    def test_categorize_email_missing_fields(self) -> None:
        """Test handling response with missing required fields."""
        service, _ = service_with(json.dumps({"category": "Work"}))  # Missing explanation

        category, explanation = service.categorize_email("Test email content")

        assert category == "Work"
        assert explanation == ""  # Default empty explanation

    def test_categorize_email_api_error(self) -> None:
        """Test handling API errors during categorization."""
        service, _ = service_with(Exception("API Error"))

        with pytest.raises(LLMCategorizationError) as exc_info:
            service.categorize_email("Test email content")

        assert "LLM categorization failed" in str(exc_info.value)
        assert "API Error" in str(exc_info.value)
        assert [e["error"] for e in read_error_log()] == ["API Error"]

    def test_categorize_email_invalid_category(self) -> None:
        """An unknown category the fuzzy matcher cannot place fails the
        categorization instead of silently returning 'Other'."""
        service, _ = service_with(reply("InvalidCategory", "Test explanation"))

        with pytest.raises(LLMCategorizationError, match="Unknown category 'InvalidCategory'"):
            service.categorize_email("Test email content")

        entries = read_error_log()
        assert len(entries) == 1
        assert "Unknown category" in entries[0]["error"]
        assert "InvalidCategory" in entries[0]["error"]

    def test_categorize_email_empty_response_raises_and_logs_error(self) -> None:
        """An empty LLM response is a categorization failure, never 'Other'.

        Incident 2026-10-04: qwen2.5:7b returned 19 empty responses across
        retries with zero error-log records — every one fell through to a
        fallback category the mailbox was never configured for.
        """
        service, _ = service_with("")

        with pytest.raises(LLMCategorizationError, match="Unparseable LLM response"):
            service.categorize_email("Test email content")

        entries = read_error_log()
        assert len(entries) == 1
        assert "Unparseable LLM response" in entries[0]["error"]
        # The empty response text is visible, quoted, in the recorded error
        assert entries[0]["error"].endswith(": ''")

    def test_categorize_email_empty_category_field_raises(self) -> None:
        """An empty 'category' in otherwise-valid JSON fails instead of
        fuzzy-matching the first configured label ("" is "in" every string)."""
        service, _ = service_with(reply("", "Model returned no category"))

        with pytest.raises(LLMCategorizationError, match="empty 'category'"):
            service.categorize_email("Test email content")

        entries = read_error_log()
        assert len(entries) == 1
        assert "empty 'category' field" in entries[0]["error"]

    @pytest.mark.parametrize(
        "content,expected_category",
        [
            ("Meeting with client tomorrow", "Work"),
            ("Your subscription has been renewed", "Newsletters"),
            ("Lunch plans this weekend", "Personal"),
            ("Account balance notification", "Bills"),
        ],
    )
    def test_categorize_various_emails(self, content: str, expected_category: str) -> None:
        """Test categorizing various types of emails."""
        service, _ = service_with(reply(expected_category, "Test explanation"))

        category, explanation = service.categorize_email(content)

        assert category == expected_category
        assert explanation == "Test explanation"

    def test_categorize_email_with_reasoning(self) -> None:
        """Test categorization with detailed reasoning enabled."""
        email_content = "Project deadline reminder"
        expected_response = {"category": "Work", "explanation": "Business related"}

        # gpt-oss model on ollama with no custom prompt -> the gpt-oss default prompt
        with (
            patch.object(OllamaBackend, "ensure_running"),
            patch("email_labeler.ollama_backend.httpx.post") as mock_post,
        ):
            llm_service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="ollama",
                model="gpt-oss-instruct",
                gpt_oss_reasoning="medium",
            )
            mock_post.return_value.json.return_value = {
                "message": {"content": json.dumps(expected_response)}
            }

            llm_service.categorize_email(email_content)

        messages = mock_post.call_args[1]["json"]["messages"]

        # Should include reasoning in the prompt
        system_message = messages[0]["content"]
        assert "Reasoning: medium" in system_message

    def test_categorize_empty_email(self) -> None:
        """Test categorizing empty email content."""
        service, _ = service_with(reply("Other", "Empty email"))

        category, explanation = service.categorize_email("")

        assert category == "Other"
        assert explanation == "Empty email"

    def test_the_interaction_log_records_the_exchange(self, tmp_path: Path) -> None:
        """Each categorization appends its model, service, answer and email to the LLM log."""
        log = tmp_path / "interactions.json"
        service, _ = service_with(
            '{"category": "Work", "explanation": "x"}', model="tiny", llm_log_file=str(log)
        )

        service.categorize_email("Subject: Test\nFrom: a@b.com")

        entry = json.loads(log.read_text())
        assert entry["response"] == '{"category": "Work", "explanation": "x"}'
        assert entry["processed_email"] == "Subject: Test\nFrom: a@b.com"
        assert (entry["service"], entry["model"]) == ("stub", "tiny")
        assert entry["duration"] >= 0

    def test_custom_system_prompt(self) -> None:
        """Test using a custom system prompt."""
        custom_system = "You are a specialized email classifier."
        service, backend = service_with(reply(), system_prompt=custom_system)

        service.categorize_email("Test email")

        messages = sent_messages(backend)
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == custom_system

    def test_custom_user_prompt(self) -> None:
        """Test using a custom user prompt with template variables."""
        custom_user = "Classify: {email_content}. Categories: {categories}"
        service, backend = service_with(reply(), user_prompt=custom_user)

        service.categorize_email("Test email")

        messages = sent_messages(backend)
        assert messages[1]["role"] == "user"
        # Check that template variables were substituted
        assert "Test email" in messages[1]["content"]
        assert "Marketing" in messages[1]["content"]

    def test_template_variable_substitution(self) -> None:
        """Test that template variables are properly substituted."""
        custom_user = "Email: {email_content}\nCategories: {categories}"
        service, backend = service_with(
            reply(), categories=["Work", "Personal"], user_prompt=custom_user
        )

        service.categorize_email("Meeting tomorrow")

        user_message = sent_messages(backend)[1]["content"]
        assert "Email: Meeting tomorrow" in user_message
        assert "Categories: Work, Personal" in user_message

    def test_custom_prompts_both(self) -> None:
        """Test using both custom system and user prompts."""
        custom_system = "You are a test assistant."
        service, backend = service_with(
            reply(), system_prompt=custom_system, user_prompt="Process: {email_content}"
        )

        service.categorize_email("Test email")

        messages = sent_messages(backend)
        assert messages[0]["content"] == custom_system
        assert "Process: Test email" in messages[1]["content"]

    def test_invalid_template_variable(self) -> None:
        """Test handling of invalid template variables."""
        custom_user = "Content: {email_content}, Invalid: {nonexistent_var}"
        service, backend = service_with(reply(), user_prompt=custom_user)

        # Should not raise an error, but log a warning
        category, _ = service.categorize_email("Test email")

        assert category == "Work"
        # Invalid variable should be replaced with empty string
        assert "Invalid: " in sent_messages(backend)[1]["content"]

    def test_default_prompts_still_work(self) -> None:
        """Test that default prompts still work when no custom prompts provided."""
        service, backend = service_with(reply())

        category, _ = service.categorize_email("Test email")

        assert category == "Work"
        messages = sent_messages(backend)
        # Check default prompts are used
        assert "email categorization assistant" in messages[0]["content"].lower()
        assert "Categorize this email" in messages[1]["content"]

    def test_reasoning_template_variable(self) -> None:
        """Test that reasoning template variable works for GPT-OSS models."""
        custom_system = "Reasoning: {reasoning}\nYou are an assistant."
        service, backend = service_with(
            reply(), model="gpt-oss-instruct", system_prompt=custom_system, gpt_oss_reasoning="high"
        )

        service.categorize_email("Test email")

        assert "Reasoning: high" in sent_messages(backend)[0]["content"]


class TestOllamaNumCtx:
    """Every ollama request sizes its context window via the _CTX_LADDER (bead 0km).

    Without num_ctx, a long prompt is silently clipped to the server's
    default context (2048/4096) and gives an empty or degenerate completion.
    The native /api/chat call carries options.num_ctx that covers the prompt.
    Ollama spawns a private runner for every distinct context size, so the
    size snaps to a coarse ladder and one warm runner serves the whole batch
    (2026-10-06 runner-stampede: per-prompt sizes left five qwen2.5:7b
    runners on a 16GB M1 and runs timed out in swap).
    """

    def test_num_ctx_covers_prompt_and_snaps_to_ladder(self) -> None:
        """Needed-tokens estimate (chars/4 + response budget + slack) rounds
        UP to the next ladder rung: 4000 chars -> 2012 needed -> 2048."""
        messages: List[ChatMessage] = [{"role": "user", "content": "x" * 4000}]

        assert num_ctx(messages) == 2048

    def test_num_ctx_quantizes_incident_prompts_to_one_rung(self) -> None:
        """The 2026-10-06 wedge reproduced: two wedged prompt lengths.

        The incident's timed-out emails prompted num_ctx 2494 and 2513
        ((2494-1012)*4 = 5928 and (2513-1012)*4 = 6004 prompt chars) — two
        distinct sizes, so ollama had no matching warm runner and spawned a
        fresh 4.7GB model copy mid-run (into 28GB of swap: the >120s
        timeouts). Both must now snap to the same 4096 rung so the second
        request reuses the first one's runner.
        """
        rung_a = num_ctx([{"role": "user", "content": "x" * 5928}])
        rung_b = num_ctx([{"role": "user", "content": "x" * 6004}])

        assert rung_a == rung_b == 4096

    def test_num_ctx_exceeds_default_context_for_production_emails(self) -> None:
        """A max_content_length=6000 email clears the historical 2048 default
        (the silent-clip failure mode), landing on the 4096 rung."""
        messages: List[ChatMessage] = [{"role": "user", "content": "Subject: review\n\n" + "word " * 1200}]

        assert num_ctx(messages) == 4096

    def test_num_ctx_fits_largest_observed_prompt_on_4096(self) -> None:
        """The biggest production prompt seen in the interaction log (~12.2k
        message chars, from the pre-ladder era when -c 4096 runners spawned)
        still fits the 4096 rung with headroom for the response budget."""
        messages: List[ChatMessage] = [{"role": "user", "content": "x" * 12200}]

        # needed = 12200//4 + 500 + 512 = 4062 -> snapped to 4096
        assert num_ctx(messages) == 4096

    def test_num_ctx_beyond_ladder_serves_unquantized(self) -> None:
        """A prompt larger than the top rung keeps its exact size. Clipping it
        would bring back the empty completions that num_ctx is there to
        prevent, so such a prompt is not quantized."""
        messages: List[ChatMessage] = [{"role": "user", "content": "x" * 30000}]

        # needed = 30000//4 + 500 + 512 = 8512 > 8192
        assert num_ctx(messages) == 8512

    def test_request_carries_num_ctx_options(self) -> None:
        """The native call carries options.num_ctx sized for the prompt."""
        with (
            patch.object(OllamaBackend, "ensure_running"),
            patch("email_labeler.ollama_backend.httpx.post") as mock_post,
        ):
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="ollama",
                model="qwen2.5:7b",
                timeout=60,
            )
            mock_post.return_value.json.return_value = {
                "message": {"content": '{"category": "Work", "explanation": "ok"}'}
            }

            service.categorize_email("Subject: Quarterly review\nFrom: cfo@example.com\n\nPlease review.")

        kwargs = mock_post.call_args[1]
        assert kwargs["url"] == ollama_backend_module.OLLAMA_BASE_URL.replace("/v1", "") + "/api/chat"
        assert kwargs["timeout"] == 60
        body = kwargs["json"]
        assert body["model"] == "qwen2.5:7b"
        assert body["stream"] is False
        options = body["options"]
        assert options["num_predict"] == 500
        assert options["temperature"] == service.temperature
        assert options["num_ctx"] == num_ctx(body["messages"])

    def test_http_error_raises_and_logs(self) -> None:
        """A non-2xx ollama response surfaces as LLMCategorizationError, not silence."""
        with (
            patch.object(OllamaBackend, "ensure_running"),
            patch("email_labeler.ollama_backend.httpx.post") as mock_post,
        ):
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="ollama",
            )
            mock_post.return_value.raise_for_status.side_effect = RuntimeError(
                "ollama returned 500"
            )

            with pytest.raises(LLMCategorizationError, match="ollama returned 500"):
                service.categorize_email("Subject: test\n\nbody")

        entries = read_error_log()
        assert len(entries) == 1
        assert "ollama returned 500" in entries[0]["error"]

    def test_ollama_request_timeout_from_transform_config(self) -> None:
        """The ollama native request carries the transform.timeout."""
        with (
            patch.object(OllamaBackend, "ensure_running"),
            patch("email_labeler.ollama_backend.httpx.post") as mock_post,
        ):
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="ollama",
                timeout=120,
            )
            mock_post.return_value.json.return_value = {
                "message": {"content": '{"category": "Work", "explanation": "ok"}'}
            }
            service.categorize_email("Subject: test\n\nbody")

        assert mock_post.call_args[1]["timeout"] == 120


class TestOllamaStructuredOutput:
    """The ollama call constrains output to the category enum (bead 1mf), and
    an off-schema or non-JSON reply is an error: no text scan or fuzzy match
    rescues it."""

    def _categorize_with_reply(self, content: str) -> Tuple[str, str]:
        with (
            patch.object(OllamaBackend, "ensure_running"),
            patch("email_labeler.ollama_backend.httpx.post") as mock_post,
        ):
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="ollama",
            )
            mock_post.return_value.json.return_value = {"message": {"content": content}}
            try:
                return service.categorize_email("Subject: test\n\nbody")
            finally:
                self.request_body = mock_post.call_args[1]["json"]

    def test_request_carries_category_enum_schema(self) -> None:
        assert self._categorize_with_reply('{"category": "Work", "explanation": "ok"}') == (
            "Work",
            "ok",
        )
        assert self.request_body["format"] == {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": TEST_CATEGORIES},
                "explanation": {"type": "string"},
            },
            "required": ["category", "explanation"],
        }

    def test_non_json_reply_raises(self) -> None:
        """Free text naming a category used to be rescued by a text scan."""
        with pytest.raises(LLMCategorizationError, match="Unparseable LLM response"):
            self._categorize_with_reply("I think this is Work email.")
        assert len(read_error_log()) == 1

    def test_off_schema_category_raises(self) -> None:
        """A near-miss label used to be fuzzy-matched ('Work stuff' -> 'Work')."""
        with pytest.raises(LLMCategorizationError, match="Unknown category 'Work stuff'"):
            self._categorize_with_reply('{"category": "Work stuff", "explanation": "x"}')
        assert len(read_error_log()) == 1

    def test_non_object_json_raises(self) -> None:
        with pytest.raises(LLMCategorizationError, match="not a JSON object"):
            self._categorize_with_reply('["Work"]')


class TestResolveOllamaBinary:
    """The auto-spawn fallback must survive scheduled-run PATHs that omit Homebrew."""

    @staticmethod
    def _executable(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
        return path

    def test_prefers_path_hit(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        binary = self._executable(tmp_path / "custom" / "ollama")
        set_local_env(monkeypatch, "PATH", str(binary.parent))
        assert ollama_backend_module._resolve_ollama_binary() == str(binary)

    def test_falls_back_to_absolute_candidates_when_path_is_stripped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        binary = self._executable(tmp_path / "ollama")
        set_local_env(monkeypatch, "PATH", str(tmp_path / "empty"))
        monkeypatch.setattr(ollama_backend_module, "_OLLAMA_BIN_CANDIDATES", (str(binary),))
        assert ollama_backend_module._resolve_ollama_binary() == str(binary)

    def test_raises_naming_searched_locations_when_not_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        set_local_env(monkeypatch, "PATH", str(tmp_path / "empty"))
        monkeypatch.setattr(ollama_backend_module, "_OLLAMA_BIN_CANDIDATES", ("/nonexistent/ollama",))
        with pytest.raises(RuntimeError) as excinfo:
            ollama_backend_module._resolve_ollama_binary()
        assert "/nonexistent/ollama" in str(excinfo.value)
        assert "ollama binary not found" in str(excinfo.value)

    def test_ensure_ollama_running_spawns_resolved_binary(self) -> None:
        """Server down: spawn uses the resolved absolute path, not a bare PATH lookup."""
        backend = OllamaBackend(model="m", temperature=0.0, timeout=5)
        with (
            patch.object(ollama_backend_module, "local") as mock_local,
            patch.object(
                ollama_backend_module, "_resolve_ollama_binary", return_value="/resolved/ollama"
            ),
            patch("email_labeler.ollama_backend.httpx.get", side_effect=[OSError("down"), MagicMock()]),
            patch("email_labeler.ollama_backend.time.sleep"),
        ):
            backend.ensure_running()

        mock_local.__getitem__.assert_called_once_with("/resolved/ollama")
        mock_local.__getitem__.return_value.popen.assert_called_once_with(["serve"])
