"""Label Gmail mail, read through lieer and notmuch, with an LLM (gmail-llm)."""

from .llm_service import LLMCategorizationError, LLMService

__version__ = "2.1.0"
__all__ = [
    "LLMService",
    "LLMCategorizationError",
]
