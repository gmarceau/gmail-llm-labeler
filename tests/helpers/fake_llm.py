"""A fake LLM server on localhost for tests.

Runs a stdlib ThreadingHTTPServer on 127.0.0.1 with a free port, in a
background thread. It speaks two routes:

- POST /api/chat             ollama's native chat API (what llm_service calls)
- POST /v1/chat/completions  the OpenAI-compatible API (what openrouter_backend calls)

GET on any path answers 200 "Ollama is running", like ollama's health check.
Health checks are not counted as requests.

Each chat request takes the next scripted answer:

    fake_llm.script(["main", FakeReply(status=500), "newsletter"])

or one computed from the request body:

    fake_llm.answer_by(lambda request_json: "main")

An answer is either a category name (the server replies with the JSON object
{"category": ..., "explanation": ...} as the model's content) or a FakeReply
for raw content, HTTP errors and delays. A chat request with no answer left
gets HTTP 500 and bumps `unscripted`, so a test fails loudly instead of
hanging.
"""

import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Type, Union

OLLAMA_CHAT = "/api/chat"
OPENAI_CHAT = "/v1/chat/completions"


@dataclass
class FakeReply:
    """A scripted reply that is not a plain category.

    content: the model's text, sent as is (default: empty string).
    status: HTTP status; for anything but 200 the body is an error object.
    delay: seconds to sleep before answering (to trigger client timeouts).
    """

    content: str = ""
    status: int = 200
    delay: float = 0.0


Answer = Union[str, FakeReply]


def category_reply(category: str) -> FakeReply:
    return FakeReply(
        content=json.dumps({"category": category, "explanation": "scripted by the fake LLM"})
    )


class FakeLLMServer:
    def __init__(self, port: int = 0) -> None:
        """port 0 takes a free port; a fixed port lets a test start the server
        where a client already expects it (the ollama ensure-running test)."""
        self.requests: List[Dict[str, Any]] = []  # {"path", "json", "headers"}, chat routes only
        self.health_checks = 0
        self.unscripted = 0
        self._answers: List[Answer] = []
        self._answer_by: Optional[Callable[[Any], Answer]] = None
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", port), self._make_handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )

    # ------------------------------------------------------------ control

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}"

    @property
    def ollama_base_url(self) -> str:
        """In the form of ollama_backend.OLLAMA_BASE_URL (which ends in /v1)."""
        return self.url + "/v1"

    @property
    def openai_base_url(self) -> str:
        return self.url + "/v1"

    @property
    def request_count(self) -> int:
        return len(self.requests)

    def script(self, answers: List[Answer]) -> None:
        """Append answers, consumed one per chat request in order."""
        with self._lock:
            self._answers.extend(answers)

    def answer_by(self, fn: Callable[[Any], Answer]) -> None:
        """Answer every chat request with fn(request_json), after the script runs out."""
        self._answer_by = fn

    def start(self) -> "FakeLLMServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    # ------------------------------------------------------------ serving

    def _next_answer(self, path: str, body: Any, headers: Dict[str, str]) -> Optional[FakeReply]:
        with self._lock:
            # Header names lowercased, so tests need not know the client's casing.
            self.requests.append({"path": path, "json": body, "headers": headers})
            if self._answers:
                answer = self._answers.pop(0)
            elif self._answer_by is not None:
                answer = self._answer_by(body)
            else:
                self.unscripted += 1
                return None
        return category_reply(answer) if isinstance(answer, str) else answer

    def _make_handler(self) -> Type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # keep test output quiet
                pass

            def _send(self, status: int, payload: Any) -> None:
                data = (json.dumps(payload) if not isinstance(payload, str) else payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client gave up (timeout tests)

            def do_GET(self) -> None:
                with fake._lock:
                    fake.health_checks += 1
                self._send(200, "Ollama is running")

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else None
                except json.JSONDecodeError:
                    body = raw.decode(errors="replace")
                if self.path not in (OLLAMA_CHAT, OPENAI_CHAT):
                    self._send(404, {"error": f"fake LLM: no route {self.path}"})
                    return
                reply = fake._next_answer(
                    self.path, body, {k.lower(): v for k, v in self.headers.items()}
                )
                if reply is None:
                    self._send(500, {"error": "fake LLM: no scripted answer for this request"})
                    return
                if reply.delay:
                    time.sleep(reply.delay)
                if reply.status != 200:
                    self._send(reply.status, {"error": f"fake LLM: scripted HTTP {reply.status}"})
                elif self.path == OLLAMA_CHAT:
                    self._send(
                        200,
                        {
                            "model": (body or {}).get("model", "fake") if isinstance(body, dict) else "fake",
                            "message": {"role": "assistant", "content": reply.content},
                            "done": True,
                        },
                    )
                else:
                    self._send(
                        200,
                        {
                            "id": "chatcmpl-fake",
                            "object": "chat.completion",
                            "created": 0,
                            "model": (body or {}).get("model", "fake") if isinstance(body, dict) else "fake",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": reply.content},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        },
                    )

        return Handler
