"""Label Gmail mail, read through lieer and notmuch, with an LLM (gmail-llm)."""

from .email_processor import EmailProcessor
from .llm_service import LLMCategorizationError, LLMService

__version__ = "2.1.0"
__all__ = [
    "EmailProcessor",
    "LLMService",
    "LLMCategorizationError",
]
