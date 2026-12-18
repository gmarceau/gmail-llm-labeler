"""'label': classify mail read from notmuch, as notmuch tag --batch lines.

    notmuch_mail.search -> classify.classify_email (sender rule, else the LLM)
    -> the load settings' actions -> tag_lines.render

    -> notmuch_mail.apply (notmuch tag --batch), unless --dry-run

State lives in notmuch: a message is done when it carries a category tag, and
'label' adds "not tag:<category>" for every configured category to the query
(exclude_done), whatever extract.notmuch_query says. A second run finds nothing
to do. No state file, no database.

Each message's lines are applied right away, then printed, so a run that is
stopped keeps the messages it finished and the output lists only what was
written. --dry-run prints the same lines and writes nothing.

The config is LabelConfig (label_config.py), checked in full at load.

After transform.max_consecutive_failures classifications fail in a row, the
run stops (TooManyFailures) and leaves the rest for the next run. Only an LLM
answer resets the streak: a sender-rule message asks no LLM, so it says
nothing about whether the LLM is back.
"""

import logging
from typing import List, Mapping, Protocol, Sequence, TextIO, Tuple

from plumbum import local

from . import openrouter_backend
from .classify import EmailRecord, classify_email
from .config import ConfigError, get_default_log_dir
from .errors import CLIError
from .label_config import LabelConfig, LabelPaths
from .llm_backend import LLMBackend
from .llm_service import LLMService
from .notmuch_mail import apply, search
from .ollama_backend import OllamaBackend
from .tag_lines import TagDecision, render

logger = logging.getLogger(__name__)

class TooManyFailures(CLIError):
    """The run stopped after too many classifications failed in a row."""


# The backends 'label --backend' takes. ollama is the default and the only one
# a config file or the scheduled run uses; openrouter runs only on demand.
BACKENDS = ("ollama", "openrouter")

KNOWN_ACTIONS = {"apply_label", "archive", "mark_as_read", "star", "apply_category_tab"}


def exclude_done(query: str, categories: Sequence[str]) -> str:
    """query, minus the mail that already carries a category tag (done).

    Category names are quoted as notmuch query terms (inner quotes doubled),
    so any name the config allows is matched exactly.
    """
    if not categories:
        raise ValueError("no categories: cannot tell which mail is already done")
    done = " or ".join('tag:"' + c.replace('"', '""') + '"' for c in categories)
    # notmuch reads "*" as "all mail" only when it is the whole query.
    if query.strip() == "*":
        return f"not ({done})"
    return f"({query}) and not ({done})"


class LoadSettings(Protocol):
    """The load settings decision_for reads (LabelLoad; read-only here, so
    lists and tuples fit)."""

    @property
    def category_actions(self) -> Mapping[str, Sequence[str]]: ...
    @property
    def default_actions(self) -> Sequence[str]: ...
    @property
    def category_tab_map(self) -> Mapping[str, str]: ...


def decision_for(
    message_id: str, subject: str, category: str, source: str, load: LoadSettings
) -> TagDecision:
    """The tag changes for a category, from the load settings.

    The category tag is always added: it is what marks a message as done.
    LabelConfig already rejects unknown actions at load; the check here
    guards a load built in code.
    """
    actions = load.category_actions.get(category, load.default_actions)
    unknown = set(actions) - KNOWN_ACTIONS
    if unknown:
        raise ConfigError(f"unknown action(s) for category {category!r}: {sorted(unknown)}")
    return TagDecision(
        message_id=message_id,
        category=category,
        source=source,
        subject=subject,
        archive="archive" in actions,
        mark_as_read="mark_as_read" in actions,
        star="star" in actions,
        tab=load.category_tab_map.get(category) if "apply_category_tab" in actions else None,
    )


LLM_LOG_NAME = "llm_interactions.json"
ERROR_LOG_NAME = "categorization_errors.log"


def log_path(value: str | None, default_name: str) -> str:
    """A log path from the paths: block, absolute. Unset, it is default_name
    in the default log directory; no env var is read."""
    path = local.path(value) if value else get_default_log_dir() / default_name
    return str(path)


def _log_path(value: str | None, default_name: str) -> str:
    """log_path, its directory created."""
    path = log_path(value, default_name)
    local.path(path).dirname.mkdir()
    return path


def make_llm(
    config: LabelConfig, paths: LabelPaths | None = None, backend: str = "ollama"
) -> LLMService:
    """The LLM service for the config. paths (the same file's paths: block)
    says where its logs go, a log it leaves unset going to the default log
    directory.

    backend is the --backend flag: ollama (transform.model at
    transform.ollama_base_url), or openrouter (transform.openrouter's model
    and key file). Only the flag picks openrouter; the config cannot
    (label_config.ON_DEMAND_ERROR).
    """
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}: expected one of {list(BACKENDS)}")
    t = config.transform
    paths = paths or LabelPaths()
    chosen: LLMBackend
    if backend == "ollama":
        chosen = OllamaBackend(
            model=t.model,
            temperature=t.temperature,
            timeout=t.timeout,
            base_url=t.ollama_base_url,
            think=t.think,
        )
    else:
        chosen = openrouter_backend.OpenRouterBackend(
            model=t.openrouter.model,
            key_file=t.openrouter.key_file,
            temperature=t.temperature,
            timeout=t.timeout,
            # Looked up at call time, so the tests can point it at the fake server.
            base_url=openrouter_backend.OPENROUTER_BASE_URL,
        )
    return LLMService(
        categories=list(t.categories),
        max_content_length=t.max_content_length,
        gpt_oss_reasoning=t.gpt_oss_reasoning,
        temperature=t.temperature,
        timeout=t.timeout,
        system_prompt=t.system_prompt,
        user_prompt=t.user_prompt,
        llm_log_file=_log_path(paths.llm_log_file, LLM_LOG_NAME),
        error_log_file=_log_path(paths.error_log_file, ERROR_LOG_NAME),
        backend=chosen,
    )


def run(
    config: LabelConfig,
    limit: int | None,
    out: TextIO,
    dry_run: bool,
    llm: LLMService | None = None,
    paths: LabelPaths | None = None,
    backend: str = "ollama",
) -> int:
    """Classify the mail the query selects, apply its tag lines and print them.

    With dry_run, print only and write nothing. Returns the number of messages
    that failed to classify (logged, skipped). A notmuch failure (NotmuchError)
    stops the run: the message being written keeps no category tag, so the
    next run picks it up again. max_consecutive_failures failures in a row
    stop it too (TooManyFailures), keeping what was written so far.

    backend (the --backend flag) picks the LLM when llm is not given (make_llm).
    """
    query = exclude_done(config.extract.notmuch_query, config.transform.categories)
    records = search(query, limit, config.extract.lieer_maildir)
    logger.info(f"label{' --dry-run' if dry_run else ''}: {len(records)} message(s) selected")
    llm_categorize = (llm or make_llm(config, paths, backend)).categorize_email
    max_streak = config.transform.max_consecutive_failures
    failures = 0
    streak = 0

    def categorize(content: str) -> Tuple[str, str]:
        nonlocal streak
        answer = llm_categorize(content)
        streak = 0  # the LLM answered
        return answer

    for rec in records:
        mail = EmailRecord(
            id=rec["id"],
            subject=rec["subject"],
            sender=rec["from"],
            content=rec["body"],
            received_date=rec["date"],
            headers=rec["headers"],
            has_unsubscribe=rec["has_unsubscribe"],
        )
        try:
            decision = classify_email(mail, config.transform, categorize)
        except Exception as e:
            failures += 1
            streak += 1
            logger.error(f"cannot classify {rec['id']!r} ({rec['subject']!r}): {e}")
            if streak >= max_streak:
                raise TooManyFailures(
                    f"stopped after {streak} consecutive failures "
                    f"(transform.max_consecutive_failures); the remaining "
                    f"message(s) are left for the next run"
                ) from e
            continue
        lines: List[str] = render(
            decision_for(rec["id"], rec["subject"], decision.category, decision.source, config.load)
        )
        if not dry_run:
            apply(lines)
        out.write("\n".join(lines) + "\n")
        out.flush()
    return failures
