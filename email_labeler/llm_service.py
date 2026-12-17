"""LLM service for email categorization."""

import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .llm_backend import ChatMessage, LLMBackend
from .ollama_backend import OllamaBackend


class LLMCategorizationError(Exception):
    """Exception raised when LLM categorization fails."""

    pass


# Default prompts
DEFAULT_SYSTEM_PROMPT = "You are an email categorization assistant. Always respond with a valid JSON object containing 'category' and 'explanation' fields."

DEFAULT_SYSTEM_PROMPT_GPT_OSS = """Reasoning: {reasoning}
You are an email categorization assistant.An email that is a notification should always be categorized as 'Notifications'.Always respond with a valid JSON object containing 'category' and 'explanation' fields."""

DEFAULT_USER_PROMPT = """Categorize this email into exactly ONE of these categories:

{categories}

Email content:
{email_content}

Respond with a JSON object:
{{
    "explanation": "<brief reason for this categorization>",
    "category": "<exact category name from the list>",

}}"""


# The services LLMService builds a backend for itself. label builds its
# backend (ollama, or openrouter on demand) and passes it in.
_SUPPORTED_SERVICES = ("ollama",)

# Model used when the caller doesn't pass one. label always passes
# config.transform.model; these defaults only serve standalone LLMService use.
_DEFAULT_MODELS = {"ollama": "llama3.1"}


class LLMService:
    """Categorizes one email with an LLM.

    The shared part lives here: prompt rendering, truncation, response
    parsing, the interaction and error logs. The request itself goes to a
    backend (llm_backend.LLMBackend): the one passed in, or an
    ollama_backend.OllamaBackend for the "ollama" service.
    """

    def __init__(
        self,
        categories: List[str],
        max_content_length: int = 4000,
        model: Optional[str] = None,
        service: str = "ollama",
        gpt_oss_reasoning: str = "medium",
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        temperature: float = 0.0,
        timeout: int = 30,
        llm_log_file: Optional[str] = None,
        error_log_file: Optional[str] = None,
        backend: Optional[LLMBackend] = None,
    ):
        """Initialize the service.

        Args:
            categories: List of category labels for email classification.
            max_content_length: Maximum length of email content before truncation.
            model: Optional model name. If not provided, uses the per-service
                default — label always passes config.transform.model.
            service: Which backend to build when none is passed: "ollama"
                (case-insensitive), the only one.
            gpt_oss_reasoning: Reasoning-effort level ("low"/"medium"/"high") rendered
                into the default gpt-oss system prompt; unused with a custom
                system_prompt. Mirrors transform.gpt_oss_reasoning.
            system_prompt: Optional custom system prompt with template support.
            user_prompt: Optional custom user prompt with template support.
            temperature: Sampling temperature.
            timeout: Request timeout (seconds) for the ollama backend built here — a hung
                call fails fast instead of parking the run forever. Mirrors the
                transform.timeout default; label always passes the config value.
            llm_log_file, error_log_file: Where to append the interaction and
                error logs (label.make_llm passes the config's paths). None:
                that log is not written.
            backend: A backend to send the requests to. When given, service
                and model are ignored and come from the backend.
        """
        if backend is None:
            service = service.lower()
            if service not in _SUPPORTED_SERVICES:
                raise ValueError(
                    f"Unknown LLM service {service!r}: expected one of {sorted(_SUPPORTED_SERVICES)}"
                )
            backend = OllamaBackend(
                model=model or _DEFAULT_MODELS[service],
                temperature=temperature,
                timeout=timeout,
            )
        self.backend: LLMBackend = backend
        self.service = backend.name
        self.model = backend.model
        self.categories = categories
        self.max_content_length = max_content_length
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.temperature = temperature
        self.timeout = timeout
        self.gpt_oss_reasoning = gpt_oss_reasoning
        self.llm_log_file = llm_log_file
        self.error_log_file = error_log_file

    def _render_template(self, template: str, variables: Dict[str, str]) -> str:
        """Render a template string with provided variables.

        Args:
            template: Template string with {variable} placeholders.
            variables: Dictionary of variable names to values.

        Returns:
            Rendered template string.
        """
        try:
            return template.format(**variables)
        except KeyError as e:
            logging.warning(f"Template variable {e} not found, using empty string")
            # Try again with missing variables as empty strings
            import re

            var_names = re.findall(r"\{(\w+)\}", template)
            safe_vars = {k: variables.get(k, "") for k in var_names}
            return template.format(**safe_vars)

    def categorize_email(self, email_content: str) -> Tuple[str, str]:
        """
        Categorizes an email using the configured LLM.
        Returns tuple of (category, explanation)
        Raises LLMCategorizationError if the LLM service fails.
        """
        # Extract subject for debugging (email_content format: "Subject: ...\nFrom: ...\n\n...")
        subject = "Unknown"
        if email_content.startswith("Subject: "):
            subject_line = email_content.split("\n", 1)[0]
            subject = subject_line.replace("Subject: ", "").strip()

        # Smart truncation: keep beginning + end to preserve footer (unsubscribe, signatures)
        if len(email_content) > self.max_content_length:
            max_len = self.max_content_length
            keep_start = int(max_len * 0.6)  # 60% from beginning
            keep_end = int(max_len * 0.4)    # 40% from end
            email_content = (
                email_content[:keep_start]
                + "\n\n...[middle content truncated]...\n\n"
                + email_content[-keep_end:]
            )
            logging.debug(f"Smart truncated email: kept first {keep_start} and last {keep_end} chars")

        # Build messages
        messages = self._build_messages(email_content)

        try:
            # Make API call
            response = self._call_llm(messages, email_content)

            # Parse and validate response (pass subject for logging)
            category, explanation = self._parse_response(response, subject)

            return category, explanation

        except Exception as e:
            logging.error(f"Error in LLM categorization with {self.model}: {str(e)}")
            logging.exception("Full exception details:")
            self._log_error(email_content, str(e))
            raise LLMCategorizationError(f"LLM categorization failed: {str(e)}") from e

    def _build_messages(self, email_content: str) -> List[ChatMessage]:
        """Render the system and user prompts into the two chat messages."""
        messages: List[ChatMessage] = []

        # Prepare template variables
        template_vars = {
            "categories": ", ".join(self.categories),
            "email_content": email_content,
            "reasoning": self.gpt_oss_reasoning,
        }

        # Determine which system prompt to use
        if self.system_prompt:
            # Use custom system prompt
            system_content = self._render_template(self.system_prompt, template_vars)
        elif self.service == "ollama" and "gpt-oss" in self.model:
            # Use default GPT-OSS system prompt
            system_content = self._render_template(DEFAULT_SYSTEM_PROMPT_GPT_OSS, template_vars)
        else:
            # Use default system prompt
            system_content = self._render_template(DEFAULT_SYSTEM_PROMPT, template_vars)

        messages.append({"role": "system", "content": system_content})

        # User prompt
        if self.user_prompt:
            # Use custom user prompt
            user_content = self._render_template(self.user_prompt, template_vars)
        else:
            # Use default user prompt
            user_content = self._render_template(DEFAULT_USER_PROMPT, template_vars)

        messages.append({"role": "user", "content": user_content})
        return messages

    def _call_llm(self, messages: List[ChatMessage], email_content: str) -> str:
        """Make the API call to the LLM."""
        start_time = time.time()

        logging.debug(f"Calling {self.service} API with model {self.model}")
        content = self.backend.complete(messages, self.categories)
        end_time = time.time()

        # Log the interaction
        self._log_interaction(start_time, end_time, content, email_content)

        return content

    def _parse_response(self, response_text: str, subject: str = "Unknown") -> Tuple[str, str]:
        """Parse and validate the LLM response.

        Empty, unparseable, or unknown-category responses raise ValueError;
        categorize_email turns that into an error-log entry and an
        LLMCategorizationError — never a silently invented category. No
        free-text scan or fuzzy match: the ollama backend constrains output to
        the category enum, so an off-schema reply is an error and the message
        stays uncategorized until the next run.
        """
        response_text = response_text.strip()
        logging.debug(f"Subject: {subject}")
        logging.debug(f"LLM response: {response_text[:500]}")

        try:
            response_json = json.loads(response_text)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Unparseable LLM response (not JSON): {response_text[:200]!r}"
            ) from e
        if not isinstance(response_json, dict):
            raise ValueError(f"Unparseable LLM response (not a JSON object): {response_text[:200]!r}")
        category = str(response_json.get("category", "")).strip()
        explanation = str(response_json.get("explanation", "")).strip()
        logging.debug(f"Categorized as: {category} - {explanation}")

        if category in self.categories:
            return category, explanation

        if not category:
            raise ValueError("LLM response JSON has an empty 'category' field")

        raise ValueError(
            f"Unknown category {category!r}: not among configured categories {self.categories}"
        )

    def _log_interaction(
        self, start_time: float, end_time: float, response: str, email_content: str
    ) -> None:
        """Log the LLM interaction for debugging."""
        log_entry = {
            "request_timestamp": start_time,
            "response_timestamp": end_time,
            "duration": end_time - start_time,
            "model": self.model,
            "service": self.service,
            "response": response,
            "processed_email": email_content,
        }
        if self.llm_log_file is None:
            return
        with open(self.llm_log_file, "a") as f:
            f.write(json.dumps(log_entry, indent=2) + "\n")

    def _log_error(self, email_content: str, error: str) -> None:
        """Log categorization errors for debugging."""
        error_entry = {
            "timestamp": datetime.now().isoformat(),
            "model": self.model,
            "error": error,
            "email_preview": email_content[:500] if email_content else "No content",
        }
        if self.error_log_file is None:
            return
        with open(self.error_log_file, "a") as f:
            f.write(json.dumps(error_entry) + "\n")
