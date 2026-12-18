"""The ollama backend: the local ollama server's native /api/chat over httpx."""

import logging
import time
from typing import Any, Dict, Literal, Sequence

import httpx
from plumbum import local
from plumbum.commands.processes import CommandNotFound

from .llm_backend import ChatMessage, category_schema

# Where ollama listens when the config sets no transform.ollama_base_url. It
# ends in /v1 (the OpenAI-compat path); the native API sits at the root.
OLLAMA_BASE_URL = "http://localhost:11434/v1"

# Response budget per request (ollama num_predict).
MAX_TOKENS = 500

# Context-size buckets for ollama num_ctx (see num_ctx). ollama
# spawns a fresh llama-server, with its own private copy of the model
# weights, for every distinct context size instead of reusing a loaded
# runner that could serve the request. Requesting num_ctx proportionate to
# each prompt therefore accumulated duplicate runners until memory pressure
# hung the machine (2026-10-06 incident: five qwen2.5:7b runners resident
# on a 16GB M1, 28GB of swap in use; a mid-run spawn took >120s to load and
# five consecutive emails timed out: the "Shortcuts automation timed out"
# report). All requests must round to one of a few coarse sizes so a single
# warm runner serves the whole batch.
_CTX_LADDER = (2048, 4096, 8192)

# Absolute fallbacks for scheduled-run environments whose PATH omits
# Homebrew (observed: PATH had ~/.cargo/bin but not /opt/homebrew/bin,
# so `local["ollama"]` raised CommandNotFound although ollama was installed).
_OLLAMA_BIN_CANDIDATES = (
    "/opt/homebrew/bin/ollama",  # macOS Apple Silicon (Homebrew)
    "/usr/local/bin/ollama",  # macOS Intel (Homebrew) / manual install
    "/usr/bin/ollama",  # Linux distro package
)


def _resolve_ollama_binary() -> str:
    """Find the ollama executable, falling back to absolute paths when PATH is stripped.

    Raises RuntimeError naming the searched locations when nothing is found,
    so the error says "ollama binary not found" instead of a bare CommandNotFound.
    """
    try:
        return str(local.which("ollama"))
    except CommandNotFound:
        pass
    for candidate in _OLLAMA_BIN_CANDIDATES:
        if local.path(candidate).access("x"):
            return candidate
    raise RuntimeError(
        "ollama binary not found: not on PATH and none of "
        + ", ".join(_OLLAMA_BIN_CANDIDATES)
        + " are executable. Install ollama or add it to PATH."
    )


def _server_url(base_url: str | None = None) -> str:
    """The native API root for base_url (default OLLAMA_BASE_URL, read at call
    time so tests can point it elsewhere): the URL minus its /v1."""
    return (base_url or OLLAMA_BASE_URL).replace("/v1", "")


def num_ctx(messages: Sequence[ChatMessage]) -> int:
    """Context window for one ollama request: sized to cover the prompt,
    then snapped UP the _CTX_LADDER to the next coarse bucket.

    Needed tokens are over-estimated at 4 chars per token (English runs
    4-5) plus the response budget and slack, so the prompt is never
    clipped. Then the ladder quantizes the result so requests of
    similar size hit the same num_ctx and ollama reuses its loaded
    runner instead of spawning a duplicate one (see _CTX_LADDER).
    """
    needed = sum(len(message["content"]) for message in messages) // 4 + MAX_TOKENS + 512
    for step in _CTX_LADDER:
        if needed <= step:
            return step
    # Beyond the ladder. This pipeline's prompts stay far below it in
    # practice (user prompt ~3.5k chars + max_content_length), so this
    # is a degenerate case: serve it unquantized rather than clip.
    return needed


class OllamaBackend:
    """Talks to the local ollama server; starts 'ollama serve' when it is down.

    Construction is pure: no server contact until the first complete().
    """

    name = "ollama"

    def __init__(
        self,
        model: str,
        temperature: float,
        timeout: int,
        base_url: str | None = None,
        think: bool | Literal["low", "medium", "high"] | None = None,
    ) -> None:
        """base_url: transform.ollama_base_url; None means OLLAMA_BASE_URL.

        think: transform.think, sent as ollama's think field. None sends
        nothing and the model's default holds. A thinking model's reasoning
        tokens count against num_predict (MAX_TOKENS), so a model that thinks
        at length can run out before it answers.
        """
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.base_url = base_url
        self.think = think

    def ensure_running(self) -> None:
        """Start ollama serve if it's not already reachable."""
        try:
            httpx.get(_server_url(self.base_url), timeout=2)
            return  # Already running
        except Exception:
            pass

        logging.info("Ollama not reachable, starting ollama serve...")
        local[_resolve_ollama_binary()].popen(["serve"])

        # Wait up to 10s for it to become ready
        for _ in range(20):
            time.sleep(0.5)
            try:
                httpx.get(_server_url(self.base_url), timeout=1)
                logging.info("Ollama started successfully.")
                return
            except Exception:
                pass

        raise RuntimeError("Timed out waiting for ollama serve to start")

    def complete(self, messages: Sequence[ChatMessage], categories: Sequence[str]) -> str:
        """Call ollama's native /api/chat over httpx.

        The OpenAI-compat /v1 endpoint drops num_ctx entirely (verified against
        ollama 0.32.5: neither a top-level num_ctx nor nested options.num_ctx
        reaches the runner) and silently clips oversized prompts to ~2k tokens
        with degenerate output (the empty completions of
        2026-10-04). The native endpoint honors options, so this backend
        calls it directly: one transport, no dummy api key. num_ctx comes
        from the coarse ladder, not the raw prompt length, so ollama
        keeps one loaded runner instead of spawning a private model copy per
        distinct prompt size (the 2026-10-06 incident, see _CTX_LADDER).
        The format field is a JSON schema (structured outputs): ollama
        constrains decoding so category can only be a configured label.
        """
        self.ensure_running()
        request: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
            "format": category_schema(categories),
            "options": {
                "num_ctx": num_ctx(messages),
                "temperature": self.temperature,
                "num_predict": MAX_TOKENS,
            },
        }
        if self.think is not None:
            request["think"] = self.think
        response = httpx.post(
            url=_server_url(self.base_url) + "/api/chat", json=request, timeout=self.timeout
        )
        response.raise_for_status()
        content = response.json()["message"]["content"]
        if not isinstance(content, str):
            raise ValueError(f"ollama reply has non-text content: {content!r}")
        return content
