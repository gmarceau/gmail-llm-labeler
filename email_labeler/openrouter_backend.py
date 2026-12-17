"""The openrouter backend: OpenRouter's OpenAI-compatible chat API over the OpenAI SDK.

The API key lives in a file (config transform.openrouter.key_file) and is read
when a request goes out, never before: building the backend or loading the
config touches no file and no network. The key goes only into the request's
Authorization header. It is never logged or printed, and never put in an
exception's text: errors about the key file name the file, not its content.

Request options (step 3c, user decision 2026-12-17): the parse path only. The
request asks for plain text and the shared parser in LLMService checks the
answer. No response_format json_schema until the user decides on structured
output (step 3e reports which models support it). No app-attribution headers
(HTTP-Referer, X-Title).
"""

from pathlib import Path
from typing import Sequence

from openai import OpenAI

from .llm_backend import ChatMessage

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Response budget per request (OpenAI max_tokens), as ollama's num_predict.
MAX_TOKENS = 500


class OpenRouterKeyError(RuntimeError):
    """The key file is missing, unreadable or empty. The text names the file only."""


def read_key(key_file: str) -> str:
    """The key in key_file (~ expanded), stripped of surrounding whitespace."""
    path = Path(key_file).expanduser()
    try:
        key = path.read_text().strip()
    except OSError as e:
        # from None: the OSError's text is only the path and the reason, but
        # nothing about reading the key needs to ride along on the error.
        raise OpenRouterKeyError(
            f"cannot read the openrouter key file {path}: {e.strerror or type(e).__name__}"
        ) from None
    if not key:
        raise OpenRouterKeyError(f"the openrouter key file {path} is empty")
    return key


class OpenRouterBackend:
    """Sends one chat completion per email to OpenRouter.

    Construction is pure: no file read and no server contact until complete().
    base_url is there for the tests, which point it at the fake server.
    """

    name = "openrouter"

    def __init__(
        self,
        model: str,
        key_file: str,
        temperature: float,
        timeout: int,
        base_url: str = OPENROUTER_BASE_URL,
    ) -> None:
        self.model = model
        self.key_file = key_file
        self.temperature = temperature
        self.timeout = timeout
        self.base_url = base_url

    def complete(self, messages: Sequence[ChatMessage], categories: Sequence[str]) -> str:
        """Call /chat/completions and return the answer text.

        categories is unused: the parse path does not constrain the answer.
        A client per call, so the key is read at call time and held only for
        this request. max_retries=0: the SDK retries 429 and 5xx by default,
        and here one failure is one failed message, counted by the label run.
        """
        del categories
        client = OpenAI(
            api_key=read_key(self.key_file),
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=0,
        )
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": m["role"], "content": m["content"]} for m in messages],  # type: ignore[misc]
                temperature=self.temperature,
                max_tokens=MAX_TOKENS,
            )
        finally:
            client.close()
        content = response.choices[0].message.content if response.choices else None
        if not isinstance(content, str):
            raise ValueError(f"openrouter reply has no text content: {content!r}")
        return content
