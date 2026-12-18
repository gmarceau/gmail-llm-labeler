"""The interface every LLM backend implements.

A backend gets the chat messages (system + user text, already rendered) and
the category list, and returns the model's raw answer text. Everything else
is shared and lives in LLMService: prompt rendering, truncation, response
parsing, the interaction and error logs, and turning a failure into
LLMCategorizationError. A backend signals failure by raising; LLMService
catches it.
"""

from typing import Any, Dict, Protocol, Sequence, TypedDict, runtime_checkable


def category_schema(categories: Sequence[str]) -> Dict[str, Any]:
    """The JSON schema of an answer: a category from the list and an explanation.

    Both backends constrain the answer with it (ollama's format field,
    openrouter's response_format json_schema).
    """
    return {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": list(categories)},
            "explanation": {"type": "string"},
        },
        "required": ["category", "explanation"],
    }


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

        categories is there so a backend can constrain the answer (structured
        output); the answer is still checked by the shared parser.
        """
        ...
