"""LLM service for email categorization."""

import json
import logging
import os
import shutil
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import httpx
from openai import OpenAI
from plumbum import local

from .config import (
    ERROR_LOG_FILE,
    LLM_LOG_FILE,
    OLLAMA_BASE_URL,
    OPENAI_API_KEY,
)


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


# The two supported backends. Which one to call is pipeline config
# (TransformConfig.llm_service -> LLMService(service=...)), not environment.
_SUPPORTED_SERVICES = ("openai", "ollama")

# Model used when the caller doesn't pass one. The pipeline always passes
# config.transform.model; these defaults only serve standalone LLMService use.
_DEFAULT_MODELS = {"openai": "gpt-4o-mini", "ollama": "llama3.1"}

# Response budget per request — flows to OpenAI max_tokens / ollama num_predict.
_MAX_TOKENS = 500

# Context-size buckets for ollama num_ctx (see LLMService._num_ctx). ollama
# spawns a fresh llama-server — with its own private copy of the model
# weights — for every distinct context size instead of reusing a loaded
# runner that could serve the request. Requesting num_ctx proportionate to
# each prompt therefore accumulated duplicate runners until memory pressure
# wedged the machine (2026-10-06 incident: five qwen2.5:7b runners resident
# on a 16GB M1, 28GB of swap in use; a mid-run spawn took >120s to load and
# five consecutive emails timed out — the "Shortcuts automation timed out"
# report). All requests must snap to one of a few coarse sizes so a single
# warm runner serves the whole batch.
_CTX_LADDER = (2048, 4096, 8192)

# Absolute fallbacks for scheduled-run environments whose PATH omits
# Homebrew (observed: PATH had ~/.cargo/bin but not /opt/homebrew/bin,
# so `local["ollama"]` raised CommandNotFound while ollama sat installed).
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
    found = shutil.which("ollama")
    if found:
        return found
    for candidate in _OLLAMA_BIN_CANDIDATES:
        if os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError(
        "ollama binary not found: not on PATH and none of "
        + ", ".join(_OLLAMA_BIN_CANDIDATES)
        + " are executable. Install ollama or add it to PATH."
    )


class LLMService:
    """Handles email categorization using LLM (OpenAI or Ollama)."""

    def __init__(
        self,
        categories: List[str],
        max_content_length: int = 4000,
        llm_client: Optional[OpenAI] = None,
        model: Optional[str] = None,
        service: str = "openai",
        gpt_oss_reasoning: str = "medium",
        lazy_init: bool = False,
        system_prompt: Optional[str] = None,
        user_prompt: Optional[str] = None,
        temperature: float = 0.0,
        timeout: int = 30,
        llm_log_file: Optional[str] = None,
        error_log_file: Optional[str] = None,
    ):
        """Initialize the LLM client.

        Args:
            categories: List of category labels for email classification.
            max_content_length: Maximum length of email content before truncation.
            llm_client: Optional OpenAI client instance (openai service only —
                the ollama service calls its native /api/chat and never builds
                one). If not provided, creates one at init (or at first use,
                if lazy).
            model: Optional model name. If not provided, uses the per-service
                default — the pipeline always passes config.transform.model.
            service: Which backend to call: "openai" or "ollama" (case-insensitive).
                Authoritative — comes from TransformConfig.llm_service in the pipeline.
            gpt_oss_reasoning: Reasoning-effort level ("low"/"medium"/"high") rendered
                into the default gpt-oss system prompt; unused with a custom
                system_prompt. Mirrors TransformConfig.gpt_oss_reasoning.
            lazy_init: If True, delay LLM client initialization until first use.
            system_prompt: Optional custom system prompt with template support.
            user_prompt: Optional custom user prompt with template support.
            temperature: Sampling temperature.
            timeout: Request timeout (seconds) for the constructed client — a hung
                call fails fast instead of parking the pipeline forever. Mirrors the
                TransformConfig.timeout default; the pipeline always passes the
                config value.
            llm_log_file, error_log_file: Where to append the interaction and
                error logs. None means config.py's LLM_LOG_FILE/ERROR_LOG_FILE,
                which come from the CONFIG_FILE env var at import; a command
                with its own --config passes that file's paths here.
        """
        service = service.lower()
        if service not in _SUPPORTED_SERVICES:
            raise ValueError(
                f"Unknown LLM service {service!r}: expected one of {sorted(_SUPPORTED_SERVICES)}"
            )
        self.service = service
        self.categories = categories
        self.max_content_length = max_content_length
        self._lazy_init = lazy_init
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.temperature = temperature
        self.timeout = timeout
        self.gpt_oss_reasoning = gpt_oss_reasoning
        self.llm_log_file = llm_log_file
        self.error_log_file = error_log_file
        self.model = model or _DEFAULT_MODELS[service]
        # The openai service keeps an SDK client; the ollama service calls its
        # native /api/chat per request (see _call_ollama) and holds no client.
        self.llm_client: Optional[OpenAI] = llm_client if service == "openai" else None
        if service == "openai" and self.llm_client is None and not lazy_init:
            self.llm_client = self._get_llm_client()

    def _ensure_llm_client(self):
        """Ensure the OpenAI client is initialized (lazy path, openai service only)."""
        if self.service == "openai" and self.llm_client is None and self._lazy_init:
            self.llm_client = self._get_llm_client()

    def _ensure_ollama_running(self):
        """Start ollama serve if it's not already reachable."""
        try:
            httpx.get(OLLAMA_BASE_URL.replace("/v1", ""), timeout=2)
            return  # Already running
        except Exception:
            pass

        logging.info("Ollama not reachable, starting ollama serve...")
        local[_resolve_ollama_binary()].popen(["serve"])

        # Wait up to 10s for it to become ready
        for _ in range(20):
            time.sleep(0.5)
            try:
                httpx.get(OLLAMA_BASE_URL.replace("/v1", ""), timeout=1)
                logging.info("Ollama started successfully.")
                return
            except Exception:
                pass

        raise RuntimeError("Timed out waiting for ollama serve to start")

    def _get_llm_client(self) -> OpenAI:
        """Construct the OpenAI SDK client (openai service only).

        Carries self.timeout: a client without a request timeout parks its
        thread in select() forever when the call never returns (observed: a
        scheduled run hung for 27 days on one such call). The ollama service
        has no client — it calls the native /api/chat in _call_ollama.
        """
        if self.service != "openai":
            raise RuntimeError(
                f"_get_llm_client is openai-only; the {self.service!r} service "
                "uses its native transport in _call_ollama"
            )
        logging.info(f"Using OpenAI with model {self.model}")
        return OpenAI(api_key=OPENAI_API_KEY, timeout=self.timeout)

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
        self._ensure_llm_client()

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

    def _build_messages(self, email_content: str) -> list:
        """Build messages for the LLM based on the service type."""
        messages = []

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

    def _call_llm(self, messages: list, email_content: str) -> str:
        """Make the API call to the LLM."""
        start_time = time.time()

        logging.debug(f"Calling {self.service} API with model {self.model}")
        if self.service == "ollama":
            content = self._call_ollama(messages)
        else:
            assert self.llm_client is not None, "LLM client must be initialized"
            response = self.llm_client.chat.completions.create(  # type: ignore[call-overload]
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=_MAX_TOKENS,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content

        end_time = time.time()

        # Log the interaction
        self._log_interaction(start_time, end_time, content, email_content)

        return content  # type: ignore[no-any-return]

    def _call_ollama(self, messages: list) -> str:
        """Call ollama's native /api/chat over httpx.

        The OpenAI-compat /v1 endpoint drops num_ctx entirely (verified against
        ollama 0.32.5: neither a top-level num_ctx nor nested options.num_ctx
        reaches the runner) and silently clips oversized prompts to ~2k tokens
        with degenerate output — the empty-completion failure mode of
        2026-10-04. The native endpoint honors options, so the ollama service
        speaks it directly: one transport, no dummy api key. num_ctx comes
        from _num_ctx's coarse ladder, not the raw prompt length, so ollama
        keeps one loaded runner instead of spawning a private model copy per
        distinct prompt size (the 2026-10-06 runner-stampede incident).
        The format field is a JSON schema (structured outputs): ollama
        constrains decoding so category can only be a configured label.
        """
        self._ensure_ollama_running()
        response = httpx.post(
            url=OLLAMA_BASE_URL.replace("/v1", "") + "/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string", "enum": list(self.categories)},
                        "explanation": {"type": "string"},
                    },
                    "required": ["category", "explanation"],
                },
                "options": {
                    "num_ctx": self._num_ctx(messages),
                    "temperature": self.temperature,
                    "num_predict": _MAX_TOKENS,
                },
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]

    def _num_ctx(self, messages: list) -> int:
        """Context window for one ollama request: sized to cover the prompt,
        then snapped UP the _CTX_LADDER to the next coarse bucket.

        Needed tokens are over-estimated at 4 chars per token (English runs
        4-5) plus the response budget and slack, so the prompt is never
        clipped — then the ladder quantizes the result so requests of
        similar size hit the same num_ctx and ollama reuses its loaded
        runner instead of spawning a duplicate one (see _CTX_LADDER).
        """
        needed = (
            sum(len(message["content"]) for message in messages) // 4
            + _MAX_TOKENS
            + 512
        )
        for step in _CTX_LADDER:
            if needed <= step:
                return step
        # Beyond the ladder. This pipeline's prompts stay far below it in
        # practice (user prompt ~3.5k chars + max_content_length), so this
        # is a degenerate case — serve it unquantized rather than clip.
        return needed

    def _parse_response(self, response_text: str, subject: str = "Unknown") -> Tuple[str, str]:
        """Parse and validate the LLM response.

        Empty, unparseable, or unknown-category responses raise ValueError;
        categorize_email turns that into an error-log entry and an
        LLMCategorizationError — never a silently invented category. No
        free-text scan or fuzzy match: the ollama call constrains output to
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

    def _log_interaction(self, start_time: float, end_time: float, response: str, email_content: str):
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
        with open(self.llm_log_file or LLM_LOG_FILE, "a") as f:
            f.write(json.dumps(log_entry, indent=2) + "\n")

    def _log_error(self, email_content: str, error: str):
        """Log categorization errors for debugging."""
        error_entry = {
            "timestamp": datetime.now().isoformat(),
            "model": self.model,
            "error": error,
            "email_preview": email_content[:500] if email_content else "No content",
        }
        with open(self.error_log_file or ERROR_LOG_FILE, "a") as f:
            f.write(json.dumps(error_entry) + "\n")
