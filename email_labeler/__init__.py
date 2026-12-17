"""Label Gmail mail, read through lieer and notmuch, with an LLM (gmail-llm)."""

from .database import EmailDatabase
from .email_processor import EmailProcessor
from .llm_service import LLMCategorizationError, LLMService

__version__ = "2.1.0"
__all__ = [
    "EmailDatabase",
    "EmailProcessor",
    "LLMService",
    "LLMCategorizationError",
]
