"""A stub LLMBackend: no server, a fixed answer, a record of each call.

For tests of what LLMService does around the backend (prompt rendering,
truncation, parsing, logs). The real backends are pinned against a fake HTTP
server by tests/test_backend_contract.py.
"""

from typing import List, Sequence, Union

from email_labeler.llm_backend import ChatMessage


class StubBackend:
    """Records each call and answers with a fixed text, or raises the exception given."""

    name = "stub"

    def __init__(self, answer: Union[str, Exception], model: str = "stub-model") -> None:
        self.answer = answer
        self.model = model
        self.calls: List[tuple[List[ChatMessage], List[str]]] = []

    def complete(self, messages: Sequence[ChatMessage], categories: Sequence[str]) -> str:
        self.calls.append((list(messages), list(categories)))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer
