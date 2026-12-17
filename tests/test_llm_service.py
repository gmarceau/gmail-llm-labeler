"""Tests for LLMService class."""

import json
from unittest.mock import MagicMock, patch

import pytest

from email_labeler import llm_service as llm_service_module
from email_labeler.llm_service import LLMCategorizationError, LLMService
from email_labeler.pipeline.config import TransformConfig

# Test categories for all tests
TEST_CATEGORIES = ["Marketing", "Work", "Personal", "Bills", "Newsletters", "Other"]
TEST_MAX_CONTENT_LENGTH = 2000


def read_error_log():
    """Read the categorization error log for the current test.

    The autouse isolate_llm_logs fixture (conftest) redirects
    email_labeler.llm_service.ERROR_LOG_FILE to a per-test tmp file, so read
    the module attribute — not a hardcoded path — to pick the redirect up.
    """
    with open(llm_service_module.ERROR_LOG_FILE) as f:
        return [json.loads(line) for line in f if line.strip()]


class TestLLMService:
    """Test cases for LLMService class."""

    def test_init_with_client(self, mock_openai_client):
        """Test initialization with provided client."""
        model = "gpt-4"
        service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model=model,
        )

        assert service.llm_client == mock_openai_client
        assert service.model == model
        assert service.categories == TEST_CATEGORIES
        assert service.max_content_length == TEST_MAX_CONTENT_LENGTH

    def test_init_without_client_openai(self):
        """Test initialization without client for OpenAI."""
        with (
            patch("email_labeler.llm_service.OPENAI_API_KEY", "test-key"),
            patch("email_labeler.llm_service.OpenAI") as mock_openai,
        ):
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="openai",
            )

            mock_openai.assert_called_once_with(api_key="test-key", timeout=30)
            # No model passed -> the per-service default
            assert service.model == "gpt-4o-mini"

    def test_init_without_client_ollama(self):
        """Ollama init is pure: no SDK client, no server contact (bead 0km)."""
        with patch("email_labeler.llm_service.OpenAI") as mock_openai:
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="ollama",
            )

        mock_openai.assert_not_called()
        assert service.llm_client is None
        # No model passed -> the per-service default
        assert service.model == "llama3.1"

    def test_eager_init_respects_passed_model(self):
        """The eager no-client path keeps the caller's model (bead 3zj: it used
        to overwrite it with the env-knob default)."""
        with (
            patch("email_labeler.llm_service.httpx.get"),
            patch("email_labeler.llm_service.OpenAI"),
        ):
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="ollama",
                model="qwen2.5:7b",
            )

        assert service.model == "qwen2.5:7b"

    def test_service_name_is_case_insensitive(self, mock_openai_client):
        """Legacy capitalized spellings ("Ollama") normalize to the config vocabulary."""
        service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            service="Ollama",
        )

        assert service.service == "ollama"

    def test_categorize_email_success(self, real_llm_service, mock_openai_client):
        """Test successful email categorization."""
        email_content = "Meeting tomorrow at 2 PM with the development team."
        expected_response = {"category": "Work", "explanation": "Business meeting notification"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(expected_response)
        )

        category, explanation = real_llm_service.categorize_email(email_content)

        assert category == "Work"
        assert explanation == "Business meeting notification"

        # Verify the API call
        mock_openai_client.chat.completions.create.assert_called_once()
        call_args = mock_openai_client.chat.completions.create.call_args
        assert call_args[1]["model"] == "gpt-3.5-turbo"
        assert "messages" in call_args[1]

    def test_categorize_email_truncation(self, mock_openai_client):
        """Test email content truncation for long emails."""
        long_content = "A" * 3000  # Long content to test truncation
        expected_response = {"category": "Other", "explanation": "Test"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(expected_response)
        )

        # Create service with custom max_content_length
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=2000,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )
        llm_service.categorize_email(long_content)

        call_args = mock_openai_client.chat.completions.create.call_args
        content_in_prompt = call_args[1]["messages"][1]["content"]
        # Should contain the smart-truncation marker (keeps beginning + end)
        assert "[middle content truncated]" in content_in_prompt

    def test_categorize_email_invalid_json_response(self, real_llm_service, mock_openai_client):
        """Non-JSON response with no extractable category fails the
        categorization instead of silently returning 'Other'."""
        email_content = "Test email content"
        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            "Invalid JSON"
        )

        with pytest.raises(LLMCategorizationError, match="Unparseable LLM response"):
            real_llm_service.categorize_email(email_content)

        entries = read_error_log()
        assert len(entries) == 1
        assert "Unparseable LLM response" in entries[0]["error"]
        assert "Invalid JSON" in entries[0]["error"]

    def test_categorize_email_missing_fields(self, mock_openai_client):
        """Test handling response with missing required fields."""
        email_content = "Test email content"
        incomplete_response = {"category": "Work"}  # Missing explanation

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(incomplete_response)
        )

        # Create LLMService with mocked client
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        category, explanation = llm_service.categorize_email(email_content)

        assert category == "Work"
        assert explanation == ""  # Default empty explanation

    def test_categorize_email_api_error(self, mock_openai_client):
        """Test handling API errors during categorization."""
        email_content = "Test email content"
        mock_openai_client.chat.completions.create.side_effect = Exception("API Error")

        # Create LLMService with mocked client
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        with pytest.raises(LLMCategorizationError) as exc_info:
            llm_service.categorize_email(email_content)

        assert "LLM categorization failed" in str(exc_info.value)
        assert "API Error" in str(exc_info.value)

    def test_categorize_email_invalid_category(self, mock_openai_client):
        """An unknown category the fuzzy matcher cannot place fails the
        categorization instead of silently returning 'Other'."""
        email_content = "Test email content"
        response = {"category": "InvalidCategory", "explanation": "Test explanation"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        # Create LLMService with mocked client
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        with pytest.raises(LLMCategorizationError, match="Unknown category 'InvalidCategory'"):
            llm_service.categorize_email(email_content)

        entries = read_error_log()
        assert len(entries) == 1
        assert "Unknown category" in entries[0]["error"]
        assert "InvalidCategory" in entries[0]["error"]

    def test_categorize_email_empty_response_raises_and_logs_error(self, mock_openai_client):
        """An empty LLM response is a categorization failure, never 'Other'.

        Incident 2026-10-04: qwen2.5:7b returned 19 empty responses across
        retries with zero error-log records — every one fell through to a
        fallback category the mailbox was never configured for.
        """
        email_content = "Test email content"
        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = ""

        # Create LLMService with mocked client
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        with pytest.raises(LLMCategorizationError, match="Unparseable LLM response"):
            llm_service.categorize_email(email_content)

        entries = read_error_log()
        assert len(entries) == 1
        assert "Unparseable LLM response" in entries[0]["error"]
        # The empty response text is visible, quoted, in the recorded error
        assert entries[0]["error"].endswith(": ''")

    def test_categorize_email_empty_category_field_raises(self, mock_openai_client):
        """An empty 'category' in otherwise-valid JSON fails instead of
        fuzzy-matching the first configured label ("" is "in" every string)."""
        email_content = "Test email content"
        response = {"category": "", "explanation": "Model returned no category"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        # Create LLMService with mocked client
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        with pytest.raises(LLMCategorizationError, match="empty 'category'"):
            llm_service.categorize_email(email_content)

        entries = read_error_log()
        assert len(entries) == 1
        assert "empty 'category' field" in entries[0]["error"]

    def test_get_llm_client_openai(self):
        """Test getting OpenAI client."""
        with (
            patch("email_labeler.llm_service.OPENAI_API_KEY", "test-key"),
            patch("email_labeler.llm_service.OpenAI") as mock_openai,
        ):
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="openai",
                lazy_init=True,
            )
            service._get_llm_client()

            mock_openai.assert_called_with(api_key="test-key", timeout=30)

    def test_get_llm_client_ollama_raises(self):
        """_get_llm_client is openai-only; the ollama service goes native."""
        service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            service="ollama",
            lazy_init=True,
        )
        with pytest.raises(RuntimeError, match="openai-only"):
            service._get_llm_client()

    @pytest.mark.parametrize(
        "content,expected_category",
        [
            ("Meeting with client tomorrow", "Work"),
            ("Your subscription has been renewed", "Newsletters"),
            ("Lunch plans this weekend", "Personal"),
            ("Account balance notification", "Bills"),
        ],
    )
    def test_categorize_various_emails(self, mock_openai_client, content, expected_category):
        """Test categorizing various types of emails."""
        response = {"category": expected_category, "explanation": "Test explanation"}
        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        # Create LLMService with mocked client
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        category, explanation = llm_service.categorize_email(content)

        assert category == expected_category
        assert explanation == "Test explanation"

    def test_categorize_email_with_reasoning(self):
        """Test categorization with detailed reasoning enabled."""
        email_content = "Project deadline reminder"
        expected_response = {"category": "Work", "explanation": "Business related"}

        # gpt-oss model on ollama with no custom prompt -> the gpt-oss default prompt
        with (
            patch.object(LLMService, "_ensure_ollama_running"),
            patch("email_labeler.llm_service.httpx.post") as mock_post,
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

    def test_categorize_empty_email(self, mock_openai_client):
        """Test categorizing empty email content."""
        empty_content = ""
        response = {"category": "Other", "explanation": "Empty email"}
        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        # Create LLMService with mocked client
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        category, explanation = llm_service.categorize_email(empty_content)

        assert category == "Other"
        assert explanation == "Empty email"

    def test_log_interaction(self, mock_openai_client):
        """Test logging of LLM interactions."""
        # Create LLMService with mocked client
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        with (
            patch("builtins.open", create=True) as mock_open,
            patch("email_labeler.llm_service.LLM_LOG_FILE", "/tmp/test.log"),
        ):
            # Test the _log_interaction method
            llm_service._log_interaction(1.0, 2.5, '{"category": "Work"}', "Subject: Test\nFrom: a@b.com")

            mock_open.assert_called_once_with("/tmp/test.log", "a")

    def test_different_models(self):
        """Test service with different models."""
        models = ["gpt-3.5-turbo", "gpt-4", "llama2"]

        for model in models:
            mock_client = MagicMock()
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                llm_client=mock_client,
                model=model,
            )
            assert service.model == model

    def test_timeout_handling(self, mock_openai_client):
        """Test handling of API timeouts."""
        import httpx
        from openai import APITimeoutError

        email_content = "Test email"
        # openai's APITimeoutError takes the httpx.Request that timed out, not a message.
        mock_openai_client.chat.completions.create.side_effect = APITimeoutError(
            request=httpx.Request("POST", "http://localhost/v1/chat/completions")
        )

        # Create LLMService with mocked client
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        with pytest.raises(LLMCategorizationError) as exc_info:
            llm_service.categorize_email(email_content)

        assert "LLM categorization failed" in str(exc_info.value)

    def test_rate_limit_handling(self, mock_openai_client):
        """Test handling of rate limit errors."""
        from openai import RateLimitError

        email_content = "Test email"
        mock_openai_client.chat.completions.create.side_effect = RateLimitError(
            "Rate limit exceeded", response=MagicMock(), body={}
        )

        # Create LLMService with mocked client
        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        with pytest.raises(LLMCategorizationError) as exc_info:
            llm_service.categorize_email(email_content)

        assert "LLM categorization failed" in str(exc_info.value)

    def test_unsupported_service_raises(self):
        """An unknown service name fails fast instead of silently calling OpenAI."""
        with pytest.raises(ValueError, match="expected one of"):
            LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service="UnsupportedService",
            )

    def test_custom_system_prompt(self, mock_openai_client):
        """Test using a custom system prompt."""
        custom_system = "You are a specialized email classifier."
        email_content = "Test email"
        response = {"category": "Work", "explanation": "Test"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
            system_prompt=custom_system,
        )

        llm_service.categorize_email(email_content)

        call_args = mock_openai_client.chat.completions.create.call_args
        messages = call_args[1]["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == custom_system

    def test_custom_user_prompt(self, mock_openai_client):
        """Test using a custom user prompt with template variables."""
        custom_user = "Classify: {email_content}. Categories: {categories}"
        email_content = "Test email"
        response = {"category": "Work", "explanation": "Test"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
            user_prompt=custom_user,
        )

        llm_service.categorize_email(email_content)

        call_args = mock_openai_client.chat.completions.create.call_args
        messages = call_args[1]["messages"]
        assert messages[1]["role"] == "user"
        # Check that template variables were substituted
        assert "Test email" in messages[1]["content"]
        assert "Marketing" in messages[1]["content"]

    def test_template_variable_substitution(self, mock_openai_client):
        """Test that template variables are properly substituted."""
        custom_user = "Email: {email_content}\nCategories: {categories}"
        email_content = "Meeting tomorrow"
        response = {"category": "Work", "explanation": "Test"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        llm_service = LLMService(
            categories=["Work", "Personal"],
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
            user_prompt=custom_user,
        )

        llm_service.categorize_email(email_content)

        call_args = mock_openai_client.chat.completions.create.call_args
        messages = call_args[1]["messages"]
        user_message = messages[1]["content"]

        assert "Email: Meeting tomorrow" in user_message
        assert "Categories: Work, Personal" in user_message

    def test_custom_prompts_both(self, mock_openai_client):
        """Test using both custom system and user prompts."""
        custom_system = "You are a test assistant."
        custom_user = "Process: {email_content}"
        email_content = "Test email"
        response = {"category": "Work", "explanation": "Test"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
            system_prompt=custom_system,
            user_prompt=custom_user,
        )

        llm_service.categorize_email(email_content)

        call_args = mock_openai_client.chat.completions.create.call_args
        messages = call_args[1]["messages"]

        assert messages[0]["content"] == custom_system
        assert "Process: Test email" in messages[1]["content"]

    def test_invalid_template_variable(self, mock_openai_client):
        """Test handling of invalid template variables."""
        custom_user = "Content: {email_content}, Invalid: {nonexistent_var}"
        email_content = "Test email"
        response = {"category": "Work", "explanation": "Test"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
            user_prompt=custom_user,
        )

        # Should not raise an error, but log a warning
        category, explanation = llm_service.categorize_email(email_content)

        assert category == "Work"
        call_args = mock_openai_client.chat.completions.create.call_args
        messages = call_args[1]["messages"]
        # Invalid variable should be replaced with empty string
        assert "Invalid: " in messages[1]["content"]

    def test_default_prompts_still_work(self, mock_openai_client):
        """Test that default prompts still work when no custom prompts provided."""
        email_content = "Test email"
        response = {"category": "Work", "explanation": "Test"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-3.5-turbo",
        )

        category, explanation = llm_service.categorize_email(email_content)

        assert category == "Work"
        call_args = mock_openai_client.chat.completions.create.call_args
        messages = call_args[1]["messages"]

        # Check default prompts are used
        assert "email categorization assistant" in messages[0]["content"].lower()
        assert "Categorize this email" in messages[1]["content"]

    def test_reasoning_template_variable(self, mock_openai_client):
        """Test that reasoning template variable works for GPT-OSS models."""
        custom_system = "Reasoning: {reasoning}\nYou are an assistant."
        email_content = "Test email"
        response = {"category": "Work", "explanation": "Test"}

        mock_openai_client.chat.completions.create.return_value.choices[0].message.content = (
            json.dumps(response)
        )

        llm_service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=TEST_MAX_CONTENT_LENGTH,
            llm_client=mock_openai_client,
            model="gpt-oss-instruct",
            system_prompt=custom_system,
            gpt_oss_reasoning="high",
        )

        llm_service.categorize_email(email_content)

        call_args = mock_openai_client.chat.completions.create.call_args
        messages = call_args[1]["messages"]

        assert "Reasoning: high" in messages[0]["content"]


class TestClientTimeout:
    """Every constructed LLM client carries a request timeout (bead omm).

    A scheduled run whose LLM call never returned hung for 27 days in select()
    on a socket — no client may be constructed without a timeout again. The
    timeout source is TransformConfig.timeout (the yaml transform.timeout knob),
    passed the same way the pipeline passes it.
    """

    def test_openai_client_timeout_from_transform_config(self):
        """The openai-path client is constructed with timeout=TransformConfig.timeout."""
        config = TransformConfig(llm_service="openai", timeout=120)
        with (
            patch("email_labeler.llm_service.OPENAI_API_KEY", "test-key"),
            patch("email_labeler.llm_service.OpenAI") as mock_openai,
        ):
            LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service=config.llm_service,
                timeout=config.timeout,
            )

        mock_openai.assert_called_once_with(api_key="test-key", timeout=120)


class TestOllamaNumCtx:
    """Every ollama request sizes its context window via the _CTX_LADDER (bead 0km).

    Nothing ever set num_ctx, so long prompts silently clipped to the server's
    default context (2048/4096) and produced empty or degenerate completions.
    The native /api/chat call now carries options.num_ctx that covers the
    prompt — and, since ollama spawns a private runner for every distinct
    context size, snaps to a coarse ladder so one warm runner serves the
    whole batch (2026-10-06 runner-stampede: per-prompt sizes left five
    qwen2.5:7b runners on a 16GB M1 and runs timed out in swap).
    """

    def test_num_ctx_covers_prompt_and_snaps_to_ladder(self):
        """Needed-tokens estimate (chars/4 + response budget + slack) rounds
        UP to the next ladder rung: 4000 chars -> 2012 needed -> 2048."""
        service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=6000,
            service="ollama",
            lazy_init=True,
        )
        messages = [{"role": "user", "content": "x" * 4000}]

        assert service._num_ctx(messages) == 2048

    def test_num_ctx_quantizes_incident_prompts_to_one_rung(self):
        """The 2026-10-06 wedge reproduced: two wedged prompt lengths.

        The incident's timed-out emails prompted num_ctx 2494 and 2513
        ((2494-1012)*4 = 5928 and (2513-1012)*4 = 6004 prompt chars) — two
        distinct sizes, so ollama had no matching warm runner and spawned a
        fresh 4.7GB model copy mid-run (into 28GB of swap: the >120s
        timeouts). Both must now snap to the same 4096 rung so the second
        request reuses the first one's runner.
        """
        service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=6000,
            service="ollama",
            lazy_init=True,
        )
        rung_a = service._num_ctx([{"role": "user", "content": "x" * 5928}])
        rung_b = service._num_ctx([{"role": "user", "content": "x" * 6004}])

        assert rung_a == rung_b == 4096

    def test_num_ctx_exceeds_default_context_for_production_emails(self):
        """A max_content_length=6000 email clears the historical 2048 default
        (the silent-clip failure mode), landing on the 4096 rung."""
        service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=6000,
            service="ollama",
            lazy_init=True,
        )
        messages = [{"role": "user", "content": "Subject: review\n\n" + "word " * 1200}]

        assert service._num_ctx(messages) == 4096

    def test_num_ctx_fits_largest_observed_prompt_on_4096(self):
        """The biggest production prompt seen in the interaction log (~12.2k
        message chars, from the pre-ladder era when -c 4096 runners spawned)
        still fits the 4096 rung with headroom for the response budget."""
        service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=6000,
            service="ollama",
            lazy_init=True,
        )
        messages = [{"role": "user", "content": "x" * 12200}]

        # needed = 12200//4 + 500 + 512 = 4062 -> snapped to 4096
        assert service._num_ctx(messages) == 4096

    def test_num_ctx_beyond_ladder_serves_unquantized(self):
        """A prompt larger than the top rung keeps its exact size — clipping a
        real prompt would recreate the empty-completion failure mode that
        motivated num_ctx in the first place, so quantization yields."""
        service = LLMService(
            categories=TEST_CATEGORIES,
            max_content_length=6000,
            service="ollama",
            lazy_init=True,
        )
        messages = [{"role": "user", "content": "x" * 30000}]

        # needed = 30000//4 + 500 + 512 = 8512 > 8192
        assert service._num_ctx(messages) == 8512

    def test_request_carries_num_ctx_options(self):
        """The native call carries options.num_ctx sized for the prompt."""
        with (
            patch.object(LLMService, "_ensure_ollama_running"),
            patch("email_labeler.llm_service.httpx.post") as mock_post,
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
        assert kwargs["url"] == llm_service_module.OLLAMA_BASE_URL.replace("/v1", "") + "/api/chat"
        assert kwargs["timeout"] == 60
        body = kwargs["json"]
        assert body["model"] == "qwen2.5:7b"
        assert body["stream"] is False
        options = body["options"]
        assert options["num_predict"] == 500
        assert options["temperature"] == service.temperature
        assert options["num_ctx"] == service._num_ctx(body["messages"])

    def test_http_error_raises_and_logs(self):
        """A non-2xx ollama response surfaces as LLMCategorizationError, not silence."""
        with (
            patch.object(LLMService, "_ensure_ollama_running"),
            patch("email_labeler.llm_service.httpx.post") as mock_post,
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

    def test_ollama_request_timeout_from_transform_config(self):
        """The ollama native request carries timeout=TransformConfig.timeout."""
        config = TransformConfig(llm_service="ollama", timeout=120)
        with (
            patch.object(LLMService, "_ensure_ollama_running"),
            patch("email_labeler.llm_service.httpx.post") as mock_post,
        ):
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service=config.llm_service,
                timeout=config.timeout,
            )
            mock_post.return_value.json.return_value = {
                "message": {"content": '{"category": "Work", "explanation": "ok"}'}
            }
            service.categorize_email("Subject: test\n\nbody")

        assert mock_post.call_args[1]["timeout"] == 120

    def test_lazy_init_applies_timeout_on_first_use(self):
        """lazy_init defers client construction, but the deferred one still times out."""
        config = TransformConfig(llm_service="openai", timeout=120)
        with (
            patch("email_labeler.llm_service.OPENAI_API_KEY", "test-key"),
            patch("email_labeler.llm_service.OpenAI") as mock_openai,
        ):
            service = LLMService(
                categories=TEST_CATEGORIES,
                max_content_length=TEST_MAX_CONTENT_LENGTH,
                service=config.llm_service,
                timeout=config.timeout,
                lazy_init=True,
            )
            assert service.llm_client is None
            service._ensure_llm_client()

        mock_openai.assert_called_once_with(api_key="test-key", timeout=120)


class TestOllamaStructuredOutput:
    """The ollama call constrains output to the category enum (bead 1mf), and
    an off-schema or non-JSON reply is an error — no text-scan/fuzzy rescue."""

    def _categorize_with_reply(self, content: str):
        with (
            patch.object(LLMService, "_ensure_ollama_running"),
            patch("email_labeler.llm_service.httpx.post") as mock_post,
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

    def test_request_carries_category_enum_schema(self):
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

    def test_non_json_reply_raises(self):
        """Free text naming a category used to be rescued by a text scan."""
        with pytest.raises(LLMCategorizationError, match="Unparseable LLM response"):
            self._categorize_with_reply("I think this is Work email.")
        assert len(read_error_log()) == 1

    def test_off_schema_category_raises(self):
        """A near-miss label used to be fuzzy-matched ('Work stuff' -> 'Work')."""
        with pytest.raises(LLMCategorizationError, match="Unknown category 'Work stuff'"):
            self._categorize_with_reply('{"category": "Work stuff", "explanation": "x"}')
        assert len(read_error_log()) == 1

    def test_non_object_json_raises(self):
        with pytest.raises(LLMCategorizationError, match="not a JSON object"):
            self._categorize_with_reply('["Work"]')


class TestResolveOllamaBinary:
    """The auto-spawn fallback must survive scheduled-run PATHs that omit Homebrew."""

    def test_prefers_path_hit(self):
        with patch("shutil.which", return_value="/custom/dir/ollama"):
            assert llm_service_module._resolve_ollama_binary() == "/custom/dir/ollama"

    def test_falls_back_to_absolute_candidates_when_path_is_stripped(self, tmp_path):
        binary = tmp_path / "ollama"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        with (
            patch("shutil.which", return_value=None),
            patch.object(
                llm_service_module, "_OLLAMA_BIN_CANDIDATES", (str(binary),)
            ),
        ):
            assert llm_service_module._resolve_ollama_binary() == str(binary)

    def test_raises_naming_searched_locations_when_not_found(self):
        with (
            patch("shutil.which", return_value=None),
            patch.object(
                llm_service_module, "_OLLAMA_BIN_CANDIDATES", ("/nonexistent/ollama",)
            ),
        ):
            with pytest.raises(RuntimeError) as excinfo:
                llm_service_module._resolve_ollama_binary()
        assert "/nonexistent/ollama" in str(excinfo.value)
        assert "ollama binary not found" in str(excinfo.value)

    def test_ensure_ollama_running_spawns_resolved_binary(self):
        """Server down: spawn uses the resolved absolute path, not a bare PATH lookup."""
        service = LLMService.__new__(LLMService)  # no __init__: only module state is used
        with (
            patch.object(llm_service_module, "local") as mock_local,
            patch.object(
                llm_service_module, "_resolve_ollama_binary", return_value="/resolved/ollama"
            ),
            patch.object(llm_service_module.httpx, "get", side_effect=[OSError("down"), MagicMock()]),
            patch.object(llm_service_module.time, "sleep"),
        ):
            service._ensure_ollama_running()

        mock_local.__getitem__.assert_called_once_with("/resolved/ollama")
        mock_local.__getitem__.return_value.popen.assert_called_once_with(["serve"])
