"""Email classification with no I/O: sender rules, the LLM input, escalation.

Everything that decides a category, except the LLM call itself, lives here:
the known-sender shortcut (sender_rules), the header block and the advisory
"Signals:" block, Re:/Fwd: stripping, the body modes (none/head/full), the
body-head escalation of a header-only `main`, the confidence score, and
strip_html.

The caller passes in what does I/O: `categorize` (content -> (category,
explanation), the LLM call), and optionally `strip` (HTML -> text, defaults to
strip_html) and `count` (a metric name -> None hook, called at the moments the
old TransformStage incremented its metrics).

The old TransformStage delegates here until the cutover, so its tests keep
guarding this code.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Protocol, Sequence, Tuple

from bs4 import BeautifulSoup

from .gmail_utils import (
    compute_sender_signals,
    extract_address,
    extract_domain,
    format_classification_headers,
    format_signals_block,
    strip_reply_prefix,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BASE_CONFIDENCE",
    "ClassifySettings",
    "Decision",
    "EscalationSettings",
    "Mail",
    "build_email_content",
    "build_signals",
    "calculate_confidence",
    "classify_email",
    "compute_sender_signals",
    "extract_address",
    "extract_domain",
    "format_classification_headers",
    "format_signals_block",
    "is_ruled_or_personal_sender",
    "sender_rule",
    "sender_shortcut",
    "should_escalate",
    "smart_truncate",
    "strip_html",
    "strip_reply_prefix",
]


class Mail(Protocol):
    """What classification reads from a message (EmailRecord has these)."""

    id: str
    subject: str
    sender: str
    content: str
    headers: Dict[str, str]


class EscalationSettings(Protocol):
    """The escalation settings classification reads."""

    @property
    def enabled(self) -> bool: ...
    @property
    def body_head_lines(self) -> int: ...


class ClassifySettings(Protocol):
    """The transform settings classification reads. Both the old pipeline's
    TransformConfig and label's LabelTransform have these (read-only here, so
    a frozen model and a list or a tuple all fit)."""

    @property
    def categories(self) -> Sequence[str]: ...
    @property
    def sender_rules(self) -> Mapping[str, str]: ...
    @property
    def personal_domains(self) -> Sequence[str]: ...
    @property
    def llm_body_mode(self) -> str: ...
    @property
    def llm_body_head_lines(self) -> int: ...
    @property
    def max_content_length(self) -> int: ...
    @property
    def escalation(self) -> EscalationSettings: ...


Categorize = Callable[[str], Tuple[str, str]]
Strip = Callable[[str], str]
Count = Callable[[str], None]


@dataclass(frozen=True)
class Decision:
    """The category of one message and where it came from.

    source: "rule" (a sender rule, no LLM call), "llm" (one LLM call) or
    "escalated" (a second LLM call with the body head).
    """

    category: str
    explanation: str
    confidence: float
    source: str


def _no_count(name: str) -> None:
    pass


def strip_html(html_content: str) -> str:
    """Remove HTML tags and extract text content. Replace images with size-based placeholders."""
    soup = BeautifulSoup(html_content, "html.parser")

    # Replace images with size-based placeholders before extracting text
    for img in soup.find_all('img'):
        width = img.get('width')
        height = img.get('height')
        alt = img.get('alt', '')

        if width and height:
            try:
                w = int(width)
                h = int(height)
                # Categorize by size
                if w <= 10 and h <= 10:
                    placeholder = "[TRACKING-PIXEL]"
                elif w >= 500 or h >= 400:
                    placeholder = f"[LARGE-IMAGE {width}x{height}]"
                else:
                    placeholder = f"[IMAGE {width}x{height}]"
            except ValueError:
                # Non-numeric dimensions (e.g., "100%")
                placeholder = f"[IMAGE {width}x{height}]"
        else:
            # No dimensions - use alt text if available
            if alt:
                placeholder = f"[IMAGE: {alt}]"
            else:
                placeholder = "[IMAGE]"

        img.replace_with(placeholder)

    text_content = soup.get_text(separator=" ", strip=True)
    text_content = re.sub(r"\s+", " ", text_content).strip()

    # Handle plain text emails with [image: alt] format (from text/plain MIME parts)
    # Convert to our standard format: [IMAGE: alt]
    text_content = re.sub(r'\[image:\s*([^\]]+)\]', r'[IMAGE: \1]', text_content, flags=re.IGNORECASE)

    return text_content


def classify_email(
    email: Mail,
    config: ClassifySettings,
    categorize: Categorize,
    *,
    strip: Strip = strip_html,
    count: Count = _no_count,
) -> Decision:
    """Categorize one message: sender rule first, else the LLM, with escalation.

    `count` is called with "transform_sender_shortcut", "transform_llm_calls",
    "transform_signals_injected" and "transform_escalation_second_pass" just
    before the step they count, so a failing LLM call is still counted.
    """
    shortcut = sender_shortcut(email.sender, config)
    if shortcut is not None:
        count("transform_sender_shortcut")
        return shortcut
    count("transform_llm_calls")

    email_content, signals_injected = build_email_content(email, config, strip=strip)
    if signals_injected:
        count("transform_signals_injected")

    source = "llm"
    category, explanation = categorize(email_content)

    # Tiered escalation: a header-only "main" for an unruled company-domain
    # sender is exactly the recruiter/cold-mail leak — re-classify once with
    # the body head, where the tell-tale cues live. Max one extra pass.
    # "main" is the production personal-correspondence category name —
    # hardcoded by design: this gate is coupled to the configured category
    # naming, so renaming the category means updating this trigger too.
    if category == "main" and should_escalate(email, config, strip=strip):
        count("transform_escalation_second_pass")
        # The second pass rebuilds content directly; its signals flag is
        # discarded — the block is identical to the first pass's, and the
        # metric counts one injection per email.
        escalated_content, _ = build_email_content(
            email,
            config,
            body_mode="head",
            body_head_lines=config.escalation.body_head_lines,
            strip=strip,
        )
        source = "escalated"
        category, explanation = categorize(escalated_content)

    # Validate category
    if category not in config.categories:
        logger.warning(f"Unknown category '{category}' for email {email.id}, using 'main'")
        category = "main"

    return Decision(
        category=category,
        explanation=explanation,
        confidence=calculate_confidence(category, explanation),
        source=source,
    )


def sender_rule(sender: str, sender_rules: Mapping[str, str]) -> Tuple[str, str] | None:
    """The (key, category) of the sender_rules entry for this sender, or None.

    A rule key may be a full sender address (recruiter@gmail.com) or a registered
    domain (substack.com). The exact address is matched first, so a single sender on
    a personal domain can be routed even when the domain itself has no rule (or a
    different one).
    """
    for key in (extract_address(sender), extract_domain(sender)):
        if key and key in sender_rules:
            return key, sender_rules[key]
    return None


def sender_shortcut(sender: str, config: ClassifySettings) -> Decision | None:
    """Known-sender shortcut: sender_rules takes precedence over the LLM.

    Returns None (falling through to the LLM) if neither the sender's address nor its
    domain has a rule, or the matched rule's category isn't a configured category. A
    matched-but-invalid address rule does not fall back to the domain rule.
    """
    match = sender_rule(sender, config.sender_rules)
    if match is None:
        return None
    key, rule_category = match

    if rule_category not in config.categories:
        return None

    return Decision(
        category=rule_category,
        explanation=f"known sender: {key}",
        confidence=1.0,
        source="rule",
    )


def build_email_content(
    email: Mail,
    config: ClassifySettings,
    body_mode: str | None = None,
    body_head_lines: int | None = None,
    *,
    strip: Strip = strip_html,
) -> Tuple[str, bool]:
    """Build the LLM input: header-first (no fixed rules — the LLM judges from
    headers directly), with body inclusion gated by llm_body_mode.

    For header-poor mail a compact "Signals:" block of deterministic facts is
    appended (advisory only — the LLM still judges). See build_signals.

    Returns (content, signals_injected): the flag is True when a Signals
    block was appended — a real flag rather than text-sniffing, so literal
    "Signals (" text in the email itself cannot fake a count.

    `body_mode`/`body_head_lines` override the configured llm_body_mode for a
    single call (used by escalation's second pass, which forces "head").
    """
    mode = body_mode if body_mode is not None else config.llm_body_mode
    head_lines = body_head_lines if body_head_lines is not None else config.llm_body_head_lines

    header_block = format_classification_headers(email.headers)
    subject = strip_reply_prefix(email.subject)
    email_content = f"Subject: {subject}\nFrom: {email.sender}\n{header_block}"

    signals_block = build_signals(email, config)
    if signals_block:
        email_content += f"\n\n{signals_block}"

    body = ""
    if mode == "head":
        clean_content = strip(email.content)
        body = "\n".join(clean_content.splitlines()[:head_lines])
    elif mode == "full":
        body = smart_truncate(strip(email.content), config.max_content_length)

    if body:
        email_content += f"\n\n{body}"
    return email_content, bool(signals_block)


def is_ruled_or_personal_sender(sender: str, config: ClassifySettings) -> bool:
    """Whether the user has already made a judgment about this sender: a
    personal/freemail domain match, or a sender_rules entry for its exact
    address or its registered domain.

    Shared by the escalation and signals gates — the two copies of this
    check once drifted apart, so there is exactly one now.
    """
    domain = extract_domain(sender)
    return (
        domain in config.personal_domains
        or domain in config.sender_rules
        or extract_address(sender) in config.sender_rules
    )


def should_escalate(email: Mail, config: ClassifySettings, *, strip: Strip = strip_html) -> bool:
    """Whether a header-only `main` verdict warrants a body-head second pass.

    Only for an unruled company-domain sender: sender-rule shortcut hits never
    reach the LLM, and freemail/personal senders are legitimately personal, so
    neither is escalated. Requires a body with actual text to escalate.
    """
    if not config.escalation.enabled:
        return False
    # Header-only mode only: in head/full the first pass already saw MORE
    # body than the 10-line escalation pass, so a second pass adds no
    # information and can only flip verdicts on less context.
    if config.llm_body_mode != "none":
        return False
    domain = extract_domain(email.sender)
    if not domain or is_ruled_or_personal_sender(email.sender, config):
        return False
    # Gate on the text the LLM would see, not the raw bytes: a body that is
    # only HTML markup (or whitespace) strips to nothing, and the escalated
    # pass would repeat the identical header-only input at temperature 0.
    if not strip(email.content).strip():
        return False
    return True


def build_signals(email: Mail, config: ClassifySettings) -> str:
    """Deterministic advisory signals for the LLM, or "" when not applicable.

    Only emails that would otherwise reach the LLM as unruled company-domain
    mail get signals: sender-rule shortcut hits never reach here, and freemail/
    personal senders are excluded (their mail is legitimately personal). This
    keeps the block focused on the header-poor cold-mail case it was built for.

    A sender the user has *already made a judgment about* is excluded too — an
    address or domain with any sender_rules entry, not just a personal_domains
    match. The signals exist to help the LLM on senders nobody has ruled on;
    injecting a block for a ruled sender (e.g. repucci.org: main, an
    individual's own vanity domain) would contradict the prompt's statement
    that the block only appears for unruled senders.
    """
    if is_ruled_or_personal_sender(email.sender, config):
        return ""
    signals = compute_sender_signals(
        sender=email.sender,
        subject=email.subject,
        headers=email.headers,
    )
    return format_signals_block(signals)


def smart_truncate(content: str, max_content_length: int) -> str:
    """Keep beginning + end to preserve footer (unsubscribe, signatures) when over length."""
    if len(content) <= max_content_length:
        return content

    max_len = max_content_length
    keep_start = int(max_len * 0.7)  # 70% from beginning
    keep_end = int(max_len * 0.3)    # 30% from end
    logger.debug(f"Smart truncated email: kept first {keep_start} and last {keep_end} chars")
    return (
        content[:keep_start]
        + "\n\n...[middle content truncated]...\n\n"
        + content[-keep_end:]
    )


# Base confidence per category, keyed by the PRODUCTION category names
# (transaction/newsletter/marketing/cold-outreach/main) — coupled to the
# configured category naming, like the escalation gate's "main" trigger:
# renaming a category means re-keying this table. Personal correspondence
# ("main") and transactional mail ("transaction") are the high-stakes tiers —
# missing either is costly — while the bulk categories sit at the neutral
# base. A configured category absent from the table (e.g. a dev config on
# the legacy capitalized defaults) gets the same neutral base.
BASE_CONFIDENCE = {
    "main": 0.9,
    "transaction": 0.9,
    "newsletter": 0.7,
    "marketing": 0.7,
    "cold-outreach": 0.7,
}


def calculate_confidence(category: str, explanation: str) -> float:
    """Confidence score: a per-category base tier, nudged up by explanation length."""
    base_confidence = BASE_CONFIDENCE.get(category, 0.7)

    # Longer explanations read as more considered verdicts (bump capped below)
    explanation_factor = min(len(explanation) / 200, 1.0) * 0.2

    confidence = min(base_confidence + explanation_factor, 1.0)
    return round(confidence, 2)
