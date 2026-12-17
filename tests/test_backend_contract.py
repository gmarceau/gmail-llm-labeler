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

BACKENDS holds ollama and openrouter (step 3c, gmail-llm-labeler-9fs.3.3).
Ollama has no key, so for it the key test only proves that nothing picks up
the key file; for openrouter the key goes out on every request and must show
up nowhere else.

TestOllamaWire pins what is particular to ollama, over the wire: the health
check and the start of 'ollama serve' when it is down, the PATH fallback for
the binary, the num_ctx ladder, the structured-output schema, the gpt-oss
system prompt. TestOpenRouterWire pins what is particular to openrouter: the
OpenAI-compatible route, the key read from its file at each call, no
attribution headers, structured output (response_format json_schema strict,
provider.require_parameters, reasoning effort low; step 3g), no retries. The
unit tests in test_llm_service.py cover the same with
mocks. The patch targets are in ollama_backend, where the ollama code lives
(the backend interface was extracted in step 3b).
"""

import logging
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List

import pytest
from plumbum import local

import email_labeler.ollama_backend as ollama_backend_module
from email_labeler.llm_service import (
    DEFAULT_SYSTEM_PROMPT,
    LLMCategorizationError,
    LLMService,
)
from email_labeler.openrouter_backend import OpenRouterBackend
from tests.helpers import DUMMY_KEY
from tests.helpers.env import set_local_env
from tests.helpers.fake_llm import OLLAMA_CHAT, OPENAI_CHAT, FakeLLMServer, FakeReply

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


def _make_openrouter(
    fake: FakeLLMServer,
    monkeypatch: pytest.MonkeyPatch,
    key_file: Path,
    tmp_path: Path,
    model: str,
    timeout: int,
) -> LLMService:
    del monkeypatch
    backend = OpenRouterBackend(
        model=model,
        key_file=str(key_file),
        temperature=0.0,
        timeout=timeout,
        base_url=fake.openai_base_url,
    )
    return LLMService(
        categories=list(CATEGORIES),
        backend=backend,
        timeout=timeout,
        llm_log_file=str(tmp_path / "llm_interactions.json"),
        error_log_file=str(tmp_path / "categorization_errors.log"),
    )


BACKENDS = [
    Backend(name="ollama", chat_path=OLLAMA_CHAT, make=_make_ollama),
    Backend(name="openrouter", chat_path=OPENAI_CHAT, make=_make_openrouter),
]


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
        # A good answer wrapped in a markdown fence (z-ai/glm-5.3-flash, step
        # 3e): the shared parser stays strict, so this is still a failure.
        pytest.param(
            '```json\n{"category": "main", "explanation": "x"}\n```', id="fenced-json"
        ),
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
    seen: BaseException | None = exc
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
    FakeLLMServer on the port the service expects, as 'ollama serve' would.
    Everything else (local.which, local.path, local.env) is the real local."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.spawned: List[Dict[str, Any]] = []
        self.server: FakeLLMServer | None = None

    def __getitem__(self, binary: str) -> "_FakeOllamaBinary":
        self.spawned.append({"binary": binary})
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(local, name)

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
        set_local_env(monkeypatch, "PATH", str(tmp_path / "empty"))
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
        set_local_env(monkeypatch, "PATH", str(tmp_path / "empty"))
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
        self, fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body_chars: int, num_ctx: int | None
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


# --------------------------------------------------- openrouter, over the wire


class TestOpenRouterWire:
    @pytest.fixture
    def service(
        self, fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch, dummy_key_file: Path, tmp_path: Path
    ) -> Callable[..., LLMService]:
        def make(model: str = "fake-model", timeout: int = 5, key_file: Path | None = None) -> LLMService:
            return _make_openrouter(
                fake_llm, monkeypatch, key_file or dummy_key_file, tmp_path, model, timeout
            )

        return make

    def test_key_from_the_file_goes_out_as_bearer(
        self, service: Callable[..., LLMService], fake_llm: FakeLLMServer
    ) -> None:
        fake_llm.script(["main"])
        service().categorize_email(EMAIL)
        assert fake_llm.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"

    def test_key_is_read_at_each_call(
        self, service: Callable[..., LLMService], fake_llm: FakeLLMServer, tmp_path: Path
    ) -> None:
        """No file at construction is fine; the key is read when a request goes
        out, so a key written (or rotated) later is the one that is sent."""
        key_file = tmp_path / "later.key"
        svc = service(key_file=key_file)
        key_file.write_text("sk-or-v1-first\n")
        fake_llm.script(["main", "main"])
        svc.categorize_email(EMAIL)
        key_file.write_text("sk-or-v1-second\n")
        svc.categorize_email(EMAIL)
        assert [r["headers"]["authorization"] for r in fake_llm.requests] == [
            "Bearer sk-or-v1-first",
            "Bearer sk-or-v1-second",
        ]

    def test_missing_key_file_raises_naming_the_file_and_sends_nothing(
        self, service: Callable[..., LLMService], fake_llm: FakeLLMServer, tmp_path: Path
    ) -> None:
        missing = tmp_path / "nope.key"
        with pytest.raises(LLMCategorizationError, match="nope.key"):
            service(key_file=missing).categorize_email(EMAIL)
        assert fake_llm.request_count == 0

    def test_empty_key_file_raises(
        self, service: Callable[..., LLMService], fake_llm: FakeLLMServer, tmp_path: Path
    ) -> None:
        empty = tmp_path / "empty.key"
        empty.write_text("\n")
        with pytest.raises(LLMCategorizationError, match="empty"):
            service(key_file=empty).categorize_email(EMAIL)
        assert fake_llm.request_count == 0

    def test_key_file_path_expands_home(
        self, fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        set_local_env(monkeypatch, "HOME", str(tmp_path))
        (tmp_path / "k.key").write_text(DUMMY_KEY)
        backend = OpenRouterBackend(
            model="m", key_file="~/k.key", temperature=0.0, timeout=5, base_url=fake_llm.openai_base_url
        )
        fake_llm.script(["main"])
        backend.complete([{"role": "user", "content": "hi"}], CATEGORIES)
        assert fake_llm.requests[0]["headers"]["authorization"] == f"Bearer {DUMMY_KEY}"

    def test_request_body_asks_for_structured_output(
        self, service: Callable[..., LLMService], fake_llm: FakeLLMServer
    ) -> None:
        """Structured output only (user decision 2026-12-17, step 3g): a strict
        json_schema whose category enum is the configured labels, and
        provider.require_parameters so OpenRouter routes only to providers that
        honor it. Reasoning effort low (user decision); max_tokens stays 500."""
        fake_llm.script(["main"])
        service(model="z-ai/some-model").categorize_email(EMAIL)
        body = fake_llm.requests[0]["json"]
        assert body["model"] == "z-ai/some-model"
        assert body["temperature"] == 0.0
        assert body["max_tokens"] == 500
        assert body.get("stream") in (None, False)
        assert body["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "email_category",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string", "enum": CATEGORIES},
                        "explanation": {"type": "string"},
                    },
                    "required": ["category", "explanation"],
                    "additionalProperties": False,
                },
            },
        }
        assert body["provider"] == {"require_parameters": True}
        assert body["reasoning"] == {"effort": "low"}

    def test_no_attribution_headers(self, service: Callable[..., LLMService], fake_llm: FakeLLMServer) -> None:
        fake_llm.script(["main"])
        service().categorize_email(EMAIL)
        headers = fake_llm.requests[0]["headers"]
        assert "http-referer" not in headers
        assert "x-title" not in headers

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_no_retry_on_http_error(
        self, service: Callable[..., LLMService], fake_llm: FakeLLMServer, status: int
    ) -> None:
        """The SDK retries by default; here one failure is one failed message
        (the label run counts it and moves on)."""
        fake_llm.script([FakeReply(status=status), "main"])
        with pytest.raises(LLMCategorizationError):
            service().categorize_email(EMAIL)
        assert fake_llm.request_count == 1

    def test_interaction_log_names_openrouter(
        self, service: Callable[..., LLMService], fake_llm: FakeLLMServer, tmp_path: Path
    ) -> None:
        fake_llm.script(["main"])
        service().categorize_email(EMAIL)
        assert '"service": "openrouter"' in (tmp_path / "llm_interactions.json").read_text()

    def test_construction_contacts_nothing_and_reads_no_file(self, tmp_path: Path) -> None:
        backend = OpenRouterBackend(
            model="m", key_file=str(tmp_path / "absent.key"), temperature=0.0, timeout=5
        )
        assert (backend.name, backend.model) == ("openrouter", "m")
