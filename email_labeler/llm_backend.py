"""The interface every LLM backend implements.

A backend gets the chat messages (system + user text, already rendered) and
the category list, and returns the model's raw answer text. Everything else
is shared and lives in LLMService: prompt rendering, truncation, response
parsing, the interaction and error logs, and turning a failure into
LLMCategorizationError. A backend signals failure by raising; LLMService
catches it.
"""

from typing import Protocol, Sequence, TypedDict, runtime_checkable


class ChatMessage(TypedDict):
    role: str  # "system" or "user"
    content: str


@runtime_checkable
class LLMBackend(Protocol):
    # Short backend name ("ollama"); goes into the interaction log and picks
    # the gpt-oss system prompt.
    name: str
    # The model this backend asks for.
    model: str

    def complete(self, messages: Sequence[ChatMessage], categories: Sequence[str]) -> str:
        """Send one request and return the answer text, unparsed.

        categories is there so a backend can constrain the answer (ollama's
        structured output); the answer is still checked by the shared parser.
        """
        ...
