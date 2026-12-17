"""'label': classify mail read from notmuch, as notmuch tag --batch lines.

The new path, beside the old pipeline (bead gmail-llm-labeler-cdj.4):

    notmuch_mail.search -> classify.classify_email (sender rule, else the LLM)
    -> the load settings' actions -> tag_lines.render

Only --dry-run exists for now: the lines are printed and no tag is written.
Writing them is slice 2 (gmail-llm-labeler-9fs.4).
"""

import logging
from typing import List, Optional, TextIO

from .classify import classify_email
from .config import ConfigError, PathConfig
from .llm_service import LLMService
from .notmuch_mail import search
from .pipeline.base import EmailRecord
from .pipeline.config import LoadConfig, PipelineConfig
from .tag_lines import TagDecision, render

logger = logging.getLogger(__name__)

KNOWN_ACTIONS = {"apply_label", "archive", "mark_as_read", "star", "apply_category_tab"}


def decision_for(
    message_id: str, subject: str, category: str, source: str, load: LoadConfig
) -> TagDecision:
    """The tag changes for a category, from the load settings (as the old load stage).

    The category tag is always added, even with apply_labels off: it is what
    marks a message as done.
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


def make_llm(config: PipelineConfig, paths: Optional[PathConfig] = None) -> LLMService:
    """The LLM service for the config. paths (from the same --config) says where
    its logs go; without it they go to config.py's import-time defaults."""
    t = config.transform
    return LLMService(
        categories=t.categories,
        max_content_length=t.max_content_length,
        service=t.llm_service,
        model=t.model,
        gpt_oss_reasoning=t.gpt_oss_reasoning,
        temperature=t.temperature,
        timeout=t.timeout,
        system_prompt=t.system_prompt,
        user_prompt=t.user_prompt,
        llm_log_file=str(paths.llm_log_file) if paths else None,
        error_log_file=str(paths.error_log_file) if paths else None,
    )


def dry_run(
    config: PipelineConfig,
    limit: Optional[int],
    out: TextIO,
    llm: Optional[LLMService] = None,
    paths: Optional[PathConfig] = None,
) -> int:
    """Print the tag lines for the mail the query selects; write nothing.

    Returns the number of messages that failed to classify (logged, skipped).
    """
    lieer_maildir = config.extract.lieer_maildir
    if lieer_maildir is None:
        raise ConfigError("extract.lieer_maildir is not set; 'label' reads only lieer's Maildir")

    records = search(config.extract.notmuch_query, limit, lieer_maildir)
    logger.info(f"label --dry-run: {len(records)} message(s) selected")
    categorize = (llm or make_llm(config, paths)).categorize_email

    failures = 0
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
            logger.error(f"cannot classify {rec['id']!r} ({rec['subject']!r}): {e}")
            continue
        lines: List[str] = render(
            decision_for(rec["id"], rec["subject"], decision.category, decision.source, config.load)
        )
        out.write("\n".join(lines) + "\n")
        out.flush()
    return failures
