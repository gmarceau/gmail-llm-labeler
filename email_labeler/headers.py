"""Pure helpers over mail headers and senders.

Header capture lists, sender parsing (address, registered domain), reply-prefix
stripping and the deterministic sender signals the classifier shows the LLM.
No I/O.
"""

import re
from email.headerregistry import Address
from email.utils import parseaddr
from typing import Dict, List

import tldextract

# Header names (lowercase) captured from each message for sender classification.
CLASSIFICATION_HEADER_NAMES = [
    "list-unsubscribe",
    "list-unsubscribe-post",
    "list-id",
    "precedence",
    "auto-submitted",
    "x-mailer",
    "feedback-id",
    "reply-to",
    "return-path",
    "sender",
]

# Canonical-cased names of the headers above, plus From/Subject/Date, as they
# are written when the headers are shown to the LLM.
CLASSIFICATION_METADATA_HEADERS = [
    "From", "Subject", "Date",
    "List-Unsubscribe", "List-Unsubscribe-Post", "List-Id",
    "Precedence", "Auto-Submitted", "X-Mailer", "Feedback-Id",
    "Reply-To", "Return-Path", "Sender",
]

_CANONICAL_HEADER_CASE = {h.lower(): h for h in CLASSIFICATION_METADATA_HEADERS}


def format_classification_headers(headers: Dict[str, str]) -> str:
    """Format captured classification headers as canonical-cased 'Name: value' lines.

    Headers are emitted in CLASSIFICATION_HEADER_NAMES order, one per line; headers
    absent from `headers` (or with an empty value) are omitted.
    """
    lines = []
    for name in CLASSIFICATION_HEADER_NAMES:
        value = headers.get(name)
        if value:
            canonical = _CANONICAL_HEADER_CASE.get(name, name)
            lines.append(f"{canonical}: {value}")
    return "\n".join(lines)


def extract_address(sender: str) -> str:
    """Extract the bare, lowercased email address from a From/Sender header value.

    Returns "" when the header has no parseable address (used as the exact-match key
    for sender_rules, which is checked before the domain-level fallback).
    """
    _, address = parseaddr(sender)
    if not address or "@" not in address:
        return ""
    return address.lower()


def extract_domain(sender: str) -> str:
    """Extract the registered domain from a From/Sender header value using tldextract."""
    _, address = parseaddr(sender)
    if not address or "@" not in address:
        return ""
    hostname = Address(addr_spec=address).domain.lower()
    return tldextract.extract(hostname).top_domain_under_public_suffix or hostname


# Leading reply/forward markers ("Re:", "Fwd:", "Fw:"), possibly stacked
# ("Re: Fwd:"), case-insensitive. Stripped before the subject is shown to the LLM.
_REPLY_PREFIX_RE = re.compile(r"^\s*(?:(?:re|fwd?|fw)\s*:\s*)+", re.IGNORECASE)


def strip_reply_prefix(subject: str) -> str:
    """Remove leading Re:/Fwd: markers so the LLM judges the underlying subject.

    A reply/forward prefix is not itself a signal of personal correspondence — a
    recruiter or sales/fundraising sender resends "Re:" follow-ups to threads that
    were never answered. Stripping it keeps a "Re: <pitch>" from being read as a
    personal reply. Only the LLM's view is normalized; the stored subject is intact.
    """
    return _REPLY_PREFIX_RE.sub("", subject)


# Domain-name lexicon: a company domain whose label contains one of these is
# suggestive of a recruiting/GTM/agency operation (e.g. get-rockstar-hiring-ai.com,
# unifygtm.com). Substring match against the registered-domain label.
#
# Precision note (0fa): `gtm` is matched only as a *suffix* of a longer label, not as a
# bare label — `gtm.com` alone is a mundane payroll vendor (already ruled transaction),
# while `unifygtm.com`/`gtmhire.com` are the agency pattern we want. The other tokens
# are distinctive enough that a bare-label match is fine (`talent.com`, `jobs.*`).
_DOMAIN_LEXICON = ("hiring", "talent", "recruit", "staffing", "careers", "jobs")
_DOMAIN_LEXICON_SUFFIXES = ("gtm",)

# Subject lexicon: phrases common in cold recruiter/sales outreach. Matched
# case-insensitively against the reply-prefix-stripped subject.
_SUBJECT_LEXICON = (
    "opportunit",   # Opportunity / Opportunities
    "love your background",
    "backed by",
    "stealth",
    "brief chat",
    "quick chat",
    "intro call",
)
# Series A–F funding rounds ("Series A", "series C", "Series B round").
_SUBJECT_SERIES_RE = re.compile(r"\bseries\s+[a-f]\b", re.IGNORECASE)


def _extract_return_path_domain(return_path: str) -> str:
    """Registered domain of a Return-Path header value, or "" if unparseable."""
    return extract_domain(return_path)


def compute_sender_signals(
    sender: str,
    subject: str,
    headers: Dict[str, str],
) -> List[str]:
    """Compute deterministic, advisory signals about a sender/subject.

    Returns a list of short human-readable fact strings (may be empty). These are
    the raw observations; ``format_signals_block`` renders them for the prompt.
    Pure function: no I/O, no config objects.

    Sender gating (freemail and already-ruled senders never receive a block)
    lives in classify.build_signals, so "is a company domain" and "has no
    sender rule" would be constants of every emitted block — the production
    prompt states them once instead of repeating them here per email.
    """
    signals: List[str] = []

    sender_domain = extract_domain(sender)

    # (1) Domain-name lexicon hits.
    if sender_domain:
        label = sender_domain.split(".")[0]
        hits = [word for word in _DOMAIN_LEXICON if word in label]
        # Suffix-only tokens (gtm) must extend a longer label, so the bare `gtm.com`
        # payroll vendor is not swept in; `unifygtm.com` still is.
        hits += [
            suffix
            for suffix in _DOMAIN_LEXICON_SUFFIXES
            if label != suffix and label.endswith(suffix)
        ]
        if hits:
            signals.append(f"sender domain name contains recruiting/GTM words: {', '.join(hits)}")

    # (2) Return-path tells.
    return_path = headers.get("return-path", "")
    if return_path:
        if return_path == "<>":
            signals.append(
                "return-path is <> (null bounce sender), typical of automated/bulk senders"
            )
        rp_address = extract_address(return_path)
        local_part = rp_address.split("@")[0] if rp_address else ""
        if "+" in local_part:
            signals.append(
                f"return-path carries a plus-tag ({rp_address}), "
                "often used for bulk/bounce handling (VERP)"
            )
        if "srs0=" in return_path.lower() or "srs1=" in return_path.lower():
            signals.append(
                "return-path was rewritten by a forwarder (SRS0=/SRS1=), so the true sender is masked"
            )
        rp_domain = _extract_return_path_domain(return_path)
        if rp_domain and sender_domain and rp_domain != sender_domain:
            signals.append(
                f"return-path domain {rp_domain} differs from the From domain {sender_domain}"
            )

    # (3) Subject lexicon hits.
    subject_text = strip_reply_prefix(subject or "")
    subject_hits = [phrase for phrase in _SUBJECT_LEXICON if phrase in subject_text.lower()]
    if _SUBJECT_SERIES_RE.search(subject_text):
        subject_hits.append("series <funding round>")
    if "<>" in subject_text:
        subject_hits.append("<>")
    if subject_hits:
        signals.append(f"subject contains outreach phrases: {', '.join(subject_hits)}")

    return signals


def format_signals_block(signals: List[str]) -> str:
    """Render signals as a compact, clearly-labelled advisory block for the prompt.

    Returns "" for an empty list so callers can append unconditionally.
    """
    if not signals:
        return ""
    lines = "\n".join(f"- {signal}" for signal in signals)
    return f"Signals (deterministic facts, advisory only — not decisive):\n{lines}"
