"""Backend contract: what every LLM backend must do, seen from outside.

Each backend talks to the fake LLM server on localhost (tests/helpers/fake_llm.py)
over real HTTP. One parametrized set runs against every backend:

- a good answer comes back as (category, explanation);
- a malformed answer (not JSON, not an object, unknown or empty category,
  empty content) raises LLMCategorizationError;
- a reply slower than the timeout raises LLMCategorizationError, fast;
- an HTTP error raises LLMCategorizationError;
- the API key never appears in a log record, printed output, an exception's
  text or the LLM log files.

Only ollama is in BACKENDS for now. openrouter joins in step 3c
(gmail-llm-labeler-9fs.3.3). Ollama has no key, so for it the key test only
proves that nothing picks up the key file. It starts to matter with openrouter.

TestOllamaWire pins what is particular to ollama, over the wire: the health
check and the start of 'ollama serve' when it is down, the PATH fallback for
the binary, the num_ctx ladder, the structured-output schema, the gpt-oss
system prompt. The unit tests in test_llm_service.py cover the same with
mocks. When the backend interface was extracted (step 3b) these tests kept
their assertions; only the patch targets moved from llm_service to
ollama_backend, where the ollama code now lives.
"""

import logging
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

import email_labeler.ollama_backend as ollama_backend_module
from email_labeler.llm_service import (
    DEFAULT_SYSTEM_PROMPT,
    LLMCategorizationError,
    LLMService,
)
from tests.helpers import DUMMY_KEY
from tests.helpers.fake_llm import OLLAMA_CHAT, FakeLLMServer, FakeReply

CATEGORIES = ["main", "newsletter", "transaction"]
EMAIL = "Subject: Your weekly digest\nFrom: news@example.com\n\nThis week in widgets."


# ------------------------------------------------------------------ backends


@dataclass(frozen=True)
class Backend:
    """How to build one backend against the fake server.

    make(fake, monkeypatch, key_file, tmp_path, model, timeout) returns the
    service; chat_path is the route its chat requests take on the fake server.
    """

    name: str
    chat_path: str
    make: Callable[[FakeLLMServer, pytest.MonkeyPatch, Path, Path, str, int], LLMService]


def _make_ollama(
    fake: FakeLLMServer,
    monkeypatch: pytest.MonkeyPatch,
    key_file: Path,
    tmp_path: Path,
    model: str,
    timeout: int,
) -> LLMService:
    del key_file  # ollama has no key
    monkeypatch.setattr(ollama_backend_module, "OLLAMA_BASE_URL", fake.ollama_base_url)
    return LLMService(
        categories=list(CATEGORIES),
        service="ollama",
        model=model,
        timeout=timeout,
        llm_log_file=str(tmp_path / "llm_interactions.json"),
        error_log_file=str(tmp_path / "categorization_errors.log"),
    )


BACKENDS = [Backend(name="ollama", chat_path=OLLAMA_CHAT, make=_make_ollama)]


@pytest.fixture(params=BACKENDS, ids=[b.name for b in BACKENDS])
def backend(request: pytest.FixtureRequest) -> Backend:
    b: Backend = request.param
    return b


@pytest.fixture
def make_service(
    backend: Backend,
    fake_llm: FakeLLMServer,
    monkeypatch: pytest.MonkeyPatch,
    dummy_key_file: Path,
    tmp_path: Path,
) -> Callable[..., LLMService]:
    def make(model: str = "fake-model", timeout: int = 5) -> LLMService:
        return backend.make(fake_llm, monkeypatch, dummy_key_file, tmp_path, model, timeout)

    return make


@pytest.fixture
def real_logging(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    """Undo conftest's autouse mock_logging, so log calls become records caplog sees."""
    root = logging.getLogger()
    monkeypatch.setattr(logging, "debug", root.debug)
    monkeypatch.setattr(logging, "info", root.info)
    monkeypatch.setattr(logging, "warning", root.warning)
    monkeypatch.setattr(logging, "error", root.error)
    caplog.set_level(logging.DEBUG)
    return caplog


# ------------------------------------------------------------ the contract


def test_good_answer(make_service: Callable[..., LLMService], fake_llm: FakeLLMServer, backend: Backend) -> None:
    fake_llm.script(["newsletter"])
    category, explanation = make_service().categorize_email(EMAIL)
    assert category == "newsletter"
    assert explanation == "scripted by the fake LLM"
    assert [r["path"] for r in fake_llm.requests] == [backend.chat_path]


def test_request_carries_model_and_the_email(
    make_service: Callable[..., LLMService], fake_llm: FakeLLMServer
) -> None:
    fake_llm.script(["main"])
    make_service(model="some-model").categorize_email(EMAIL)
    body = fake_llm.requests[0]["json"]
    assert body["model"] == "some-model"
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user"]
    assert body["messages"][0]["content"] == DEFAULT_SYSTEM_PROMPT
    user = body["messages"][1]["content"]
    assert "This week in widgets." in user
    assert ", ".join(CATEGORIES) in user


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("not json at all", id="not-json"),
        pytest.param('["newsletter"]', id="not-an-object"),
        pytest.param('{"category": "spam", "explanation": "x"}', id="unknown-category"),
        pytest.param('{"category": "", "explanation": "x"}', id="empty-category"),
        pytest.param("", id="empty-content"),
    ],
)
def test_malformed_answer_raises(
    make_service: Callable[..., LLMService], fake_llm: FakeLLMServer, content: str
) -> None:
    fake_llm.script([FakeReply(content=content)])
    with pytest.raises(LLMCategorizationError):
        make_service().categorize_email(EMAIL)
    assert fake_llm.request_count == 1  # no retry


def test_timeout_raises_fast(make_service: Callable[..., LLMService], fake_llm: FakeLLMServer) -> None:
    fake_llm.script([FakeReply(content='{"category": "main", "explanation": "late"}', delay=3.0)])
    service = make_service(timeout=1)
    start = time.monotonic()
    with pytest.raises(LLMCategorizationError):
        service.categorize_email(EMAIL)
    assert time.monotonic() - start < 2.5


@pytest.mark.parametrize("status", [400, 404, 429, 500, 503])
def test_http_error_raises(
    make_service: Callable[..., LLMService], fake_llm: FakeLLMServer, status: int
) -> None:
    fake_llm.script([FakeReply(status=status)])
    with pytest.raises(LLMCategorizationError):
        make_service().categorize_email(EMAIL)


def _texts_of(exc: BaseException) -> List[str]:
    """str and repr of an exception and of everything it chains to."""
    texts = []
    seen: Optional[BaseException] = exc
    while seen is not None:
        texts += [str(seen), repr(seen)]
        seen = seen.__cause__ or seen.__context__
    return texts


def test_key_never_leaks(
    make_service: Callable[..., LLMService],
    fake_llm: FakeLLMServer,
    real_logging: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Good answer, malformed answer, HTTP error, timeout: the key is in none
    of the log records, printed lines, exception texts or log files."""
    fake_llm.script(
        [
            "main",
            FakeReply(content="not json"),
            FakeReply(status=401),
            FakeReply(content="{}", delay=3.0),
        ]
    )
    service = make_service(timeout=1)
    texts: List[str] = []
    service.categorize_email(EMAIL)
    for _ in range(3):
        with pytest.raises(LLMCategorizationError) as info:
            service.categorize_email(EMAIL)
        texts += _texts_of(info.value)

    out, err = capsys.readouterr()
    texts += [out, err, real_logging.text]
    for record in real_logging.records:
        texts += [record.getMessage(), repr(record.args)]
        if record.exc_info and record.exc_info[1] is not None:
            texts += _texts_of(record.exc_info[1])
    texts += [p.read_text() for p in tmp_path.rglob("*") if p.is_file() and p.name != "openrouter.key"]
    assert real_logging.records, "expected log records to check"
    leaks = [t for t in texts if DUMMY_KEY in t]
    assert leaks == []


# ------------------------------------------------------- ollama, over the wire


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


class _FakeOllamaBinary:
    """Stands in for plumbum's local: local[binary].popen(["serve"]) starts a
    FakeLLMServer on the port the service expects, as 'ollama serve' would."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.spawned: List[Dict[str, Any]] = []
        self.server: Optional[FakeLLMServer] = None

    def __getitem__(self, binary: str) -> "_FakeOllamaBinary":
        self.spawned.append({"binary": binary})
        return self

    def popen(self, args: List[str]) -> None:
        self.spawned[-1]["args"] = args
        self.server = FakeLLMServer(port=self.port).start()
        self.server.script(["transaction"])


class TestOllamaWire:
    @pytest.fixture
    def service(
        self, fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch, dummy_key_file: Path, tmp_path: Path
    ) -> Callable[..., LLMService]:
        def make(model: str = "fake-model", timeout: int = 5) -> LLMService:
            return _make_ollama(fake_llm, monkeypatch, dummy_key_file, tmp_path, model, timeout)

        return make

    def test_health_check_before_each_chat_and_no_spawn_when_running(
        self, service: Callable[..., LLMService], fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_spawn() -> str:
            raise AssertionError("ollama is running: nothing should be spawned")

        monkeypatch.setattr(ollama_backend_module, "_resolve_ollama_binary", no_spawn)
        fake_llm.script(["main", "newsletter"])
        svc = service()
        svc.categorize_email(EMAIL)
        svc.categorize_email(EMAIL)
        assert fake_llm.health_checks == 2
        assert fake_llm.request_count == 2

    def test_starts_ollama_serve_found_off_path_when_down(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dummy_key_file: Path
    ) -> None:
        """Nothing listens; PATH has no ollama; the binary is found among the
        absolute fallbacks, started with 'serve', and the call then succeeds."""
        port = _free_port()
        fake_binary = tmp_path / "bin" / "ollama"
        fake_binary.parent.mkdir()
        fake_binary.write_text("#!/bin/sh\n")
        fake_binary.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        monkeypatch.setattr(
            ollama_backend_module, "_OLLAMA_BIN_CANDIDATES", ("/nonexistent/ollama", str(fake_binary))
        )
        spawner = _FakeOllamaBinary(port)
        monkeypatch.setattr(ollama_backend_module, "local", spawner)
        monkeypatch.setattr(ollama_backend_module, "OLLAMA_BASE_URL", f"http://127.0.0.1:{port}/v1")
        svc = LLMService(
            categories=list(CATEGORIES),
            service="ollama",
            model="m",
            timeout=5,
            llm_log_file=str(tmp_path / "llm.json"),
            error_log_file=str(tmp_path / "err.log"),
        )
        try:
            category, _ = svc.categorize_email(EMAIL)
        finally:
            if spawner.server is not None:
                spawner.server.stop()
        assert category == "transaction"
        assert spawner.spawned == [{"binary": str(fake_binary), "args": ["serve"]}]
        assert spawner.server is not None and spawner.server.request_count == 1

    def test_no_binary_anywhere_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        monkeypatch.setattr(ollama_backend_module, "_OLLAMA_BIN_CANDIDATES", ("/nonexistent/ollama",))
        monkeypatch.setattr(ollama_backend_module, "OLLAMA_BASE_URL", f"http://127.0.0.1:{_free_port()}/v1")
        svc = LLMService(
            categories=list(CATEGORIES),
            service="ollama",
            model="m",
            llm_log_file=str(tmp_path / "llm.json"),
            error_log_file=str(tmp_path / "err.log"),
        )
        # categorize_email wraps every failure, this one included.
        with pytest.raises(LLMCategorizationError, match="ollama binary not found"):
            svc.categorize_email(EMAIL)

    def test_structured_output_and_options(
        self, service: Callable[..., LLMService], fake_llm: FakeLLMServer
    ) -> None:
        fake_llm.script(["main"])
        service().categorize_email(EMAIL)
        body = fake_llm.requests[0]["json"]
        assert body["stream"] is False
        assert body["format"] == {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": CATEGORIES},
                "explanation": {"type": "string"},
            },
            "required": ["category", "explanation"],
        }
        assert body["options"] == {"num_ctx": 2048, "temperature": 0.0, "num_predict": 500}

    @pytest.mark.parametrize(
        "body_chars, num_ctx",
        [(100, 2048), (6000, 4096), (20000, 8192), (40000, None)],
    )
    def test_num_ctx_snaps_to_the_ladder(
        self, fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body_chars: int, num_ctx: Optional[int]
    ) -> None:
        """None: beyond the ladder, served unquantized rather than clipped."""
        monkeypatch.setattr(ollama_backend_module, "OLLAMA_BASE_URL", fake_llm.ollama_base_url)
        svc = LLMService(
            categories=list(CATEGORIES),
            service="ollama",
            model="m",
            max_content_length=body_chars + 100,
            llm_log_file=str(tmp_path / "llm.json"),
            error_log_file=str(tmp_path / "err.log"),
        )
        fake_llm.script(["main"])
        svc.categorize_email("Subject: s\n\n" + "x" * body_chars)
        sent = fake_llm.requests[0]["json"]["options"]["num_ctx"]
        if num_ctx is None:
            assert sent > 8192
        else:
            assert sent == num_ctx

    def test_gpt_oss_gets_its_system_prompt_with_reasoning(
        self, fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(ollama_backend_module, "OLLAMA_BASE_URL", fake_llm.ollama_base_url)
        svc = LLMService(
            categories=list(CATEGORIES),
            service="ollama",
            model="gpt-oss:20b",
            gpt_oss_reasoning="high",
            llm_log_file=str(tmp_path / "llm.json"),
            error_log_file=str(tmp_path / "err.log"),
        )
        fake_llm.script(["main"])
        svc.categorize_email(EMAIL)
        system = fake_llm.requests[0]["json"]["messages"][0]["content"]
        assert system.startswith("Reasoning: high\n")
        assert "Notifications" in system

    def test_interaction_and_error_logs_are_written(
        self, service: Callable[..., LLMService], fake_llm: FakeLLMServer, tmp_path: Path
    ) -> None:
        fake_llm.script(["main", FakeReply(content="not json")])
        svc = service()
        svc.categorize_email(EMAIL)
        with pytest.raises(LLMCategorizationError):
            svc.categorize_email(EMAIL)
        assert '"service": "ollama"' in (tmp_path / "llm_interactions.json").read_text()
        assert "Unparseable" in (tmp_path / "categorization_errors.log").read_text()
