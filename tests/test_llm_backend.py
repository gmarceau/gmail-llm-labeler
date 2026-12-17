"""The backend interface: messages (system + user) and the category list in,
the raw answer text out. LLMService keeps everything else: prompt rendering,
truncation, response parsing and the interaction and error logs.

A stub backend stands in for the server here; the real ones are pinned by
tests/test_backend_contract.py.
"""

import json
from pathlib import Path
from typing import List, Sequence

import pytest

from email_labeler.llm_backend import ChatMessage, LLMBackend
from email_labeler.llm_service import LLMCategorizationError, LLMService
from email_labeler.ollama_backend import OllamaBackend
from email_labeler.openrouter_backend import OPENROUTER_BASE_URL, OpenRouterBackend

CATEGORIES = ["main", "newsletter", "transaction"]


class StubBackend:
    """Records each call and answers with a fixed text."""

    name = "stub"

    def __init__(self, answer: str, model: str = "stub-model") -> None:
        self.answer = answer
        self.model = model
        self.calls: List[tuple[List[ChatMessage], List[str]]] = []

    def complete(self, messages: Sequence[ChatMessage], categories: Sequence[str]) -> str:
        self.calls.append((list(messages), list(categories)))
        return self.answer


def _service(backend: LLMBackend, tmp_path: Path, **kwargs: object) -> LLMService:
    return LLMService(
        categories=list(CATEGORIES),
        backend=backend,
        llm_log_file=str(tmp_path / "llm_interactions.json"),
        error_log_file=str(tmp_path / "categorization_errors.log"),
        **kwargs,  # type: ignore[arg-type]
    )


def test_stub_ollama_and_openrouter_satisfy_the_protocol() -> None:
    assert isinstance(StubBackend("{}"), LLMBackend)
    assert isinstance(OllamaBackend(model="m", temperature=0.0, timeout=5), LLMBackend)
    assert isinstance(
        OpenRouterBackend(model="m", key_file="/nonexistent", temperature=0.0, timeout=5), LLMBackend
    )


def test_openrouter_talks_to_openrouter_by_default() -> None:
    assert OPENROUTER_BASE_URL == "https://openrouter.ai/api/v1"
    backend = OpenRouterBackend(model="m", key_file="/nonexistent", temperature=0.0, timeout=5)
    assert backend.base_url == OPENROUTER_BASE_URL


def test_backend_gets_rendered_messages_and_categories(tmp_path: Path) -> None:
    backend = StubBackend('{"category": "newsletter", "explanation": "a digest"}')
    service = _service(backend, tmp_path, user_prompt="Pick one of {categories}:\n{email_content}")

    assert service.categorize_email("Subject: Weekly\n\nwidgets") == ("newsletter", "a digest")

    [(messages, categories)] = backend.calls
    assert categories == CATEGORIES
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"] == "Pick one of main, newsletter, transaction:\nSubject: Weekly\n\nwidgets"


def test_service_and_model_come_from_the_backend(tmp_path: Path) -> None:
    backend = StubBackend('{"category": "main", "explanation": "x"}', model="tiny")
    service = _service(backend, tmp_path)
    service.categorize_email("Subject: hi\n\nbody")

    assert (service.service, service.model) == ("stub", "tiny")
    [entry] = [json.loads(chunk) for chunk in _json_chunks(tmp_path / "llm_interactions.json")]
    assert (entry["service"], entry["model"]) == ("stub", "tiny")


def test_shared_parsing_rejects_a_bad_answer(tmp_path: Path) -> None:
    service = _service(StubBackend('{"category": "spam", "explanation": "x"}'), tmp_path)

    with pytest.raises(LLMCategorizationError, match="Unknown category 'spam'"):
        service.categorize_email("Subject: hi\n\nbody")
    assert (tmp_path / "categorization_errors.log").read_text().count("\n") == 1


def _json_chunks(path: Path) -> List[str]:
    """The interaction log appends indented JSON objects, one after another."""
    decoder = json.JSONDecoder()
    text, index, chunks = path.read_text(), 0, []
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        if index == len(text):
            break
        obj, end = decoder.raw_decode(text, index)
        chunks.append(json.dumps(obj))
        index = end
    return chunks
