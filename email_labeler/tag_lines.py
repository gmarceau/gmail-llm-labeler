"""Turn a labeling decision into `notmuch tag --batch` input lines.

Pure: no I/O. For each message, `render` gives two lines:

    # <category> <source> <subject>
    +<category> [+<label>...] [+<tab tag>] [+flagged] [-<other tab tags>...] [-inbox] [-unread] -- id:<message id>

notmuch ignores the comment line; it is there for people reading --dry-run
output. Actions map to tags as lieer syncs them back to Gmail (see
docs/notmuch-refactor-plan.md, section 3.1):

    apply_label        +<category> (and any extra label)
    archive            -inbox
    mark_as_read       -unread
    star               +flagged
    apply_category_tab +<tab tag>, from TAB_TAGS (Gmail's primary tab is lieer's `personal`),
                       and -<tag> for each of the four other tabs

Escaping follows notmuch-tag(1), "TAG FILE FORMAT": a tag is hex-encoded
(%NN per UTF-8 byte) for anything outside a plain ASCII set; the query is
quoted with Xapian boolean-term rules. Anything the line format cannot carry
(a line break or NUL, an empty tag or id) raises ValueError.
"""

from dataclasses import dataclass
from typing import Any, List, Mapping, Tuple

# Gmail inbox tab (category_tab_map value) -> the tag lieer syncs it as.
TAB_TAGS = {
    "primary": "personal",
    "updates": "updates",
    "forums": "forums",
    "promotions": "promotions",
    "social": "social",
}

# Characters left as is in a tag; every other byte is written as %NN.
_TAG_SAFE = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.:@=+,/"
)
_LINE_BREAKERS = ("\n", "\r", "\x00")


@dataclass(frozen=True)
class TagDecision:
    """What to do to one message. Fields mirror the load settings' actions."""

    message_id: str  # without angle brackets, as notmuch prints it
    category: str
    source: str  # rule, llm or escalated
    subject: str = ""
    labels: Tuple[str, ...] = ()  # labels besides the category, if any
    archive: bool = False
    mark_as_read: bool = False
    star: bool = False
    tab: str | None = None  # a TAB_TAGS key

    @classmethod
    def from_actions(
        cls,
        message_id: str,
        category: str,
        source: str,
        subject: str,
        actions: Mapping[str, Any],
    ) -> "TagDecision":
        """Build from an actions dict shaped like tests/golden/decisions.json."""
        return cls(
            message_id=message_id,
            category=category,
            source=source,
            subject=subject,
            labels=tuple(actions.get("labels") or ()),
            archive=bool(actions.get("archive")),
            mark_as_read=bool(actions.get("mark_as_read")),
            star=bool(actions.get("star")),
            tab=actions.get("tab"),
        )


def _reject_line_breaks(value: str, what: str) -> None:
    if any(ch in value for ch in _LINE_BREAKERS):
        raise ValueError(f"{what} contains a line break or NUL: {value!r}")


def encode_tag(tag: str) -> str:
    """Hex-encode a tag name for a batch line (notmuch decodes %NN in tags)."""
    if not tag:
        raise ValueError("empty tag")
    _reject_line_breaks(tag, "tag")
    return "".join(
        ch if ch in _TAG_SAFE else "".join(f"%{b:02X}" for b in ch.encode("utf-8")) for ch in tag
    )


def quote_id_query(message_id: str) -> str:
    """`id:<message id>`, quoted by Xapian rules when needed.

    Quoting is needed when the term has whitespace or ')' or starts with '"';
    inner double quotes are then doubled. The query is never hex-decoded.
    """
    if not message_id:
        raise ValueError("empty message id")
    _reject_line_breaks(message_id, "message id")
    if message_id.startswith("<") and message_id.endswith(">"):
        raise ValueError(f"message id must be given without angle brackets: {message_id!r}")
    needs_quotes = (
        message_id.startswith('"') or ")" in message_id or any(ch.isspace() for ch in message_id)
    )
    if not needs_quotes:
        return f"id:{message_id}"
    return 'id:"' + message_id.replace('"', '""') + '"'


def _tag_changes(decision: TagDecision) -> List[str]:
    added: List[str] = []
    for label in (decision.category, *decision.labels):
        if label not in added:
            added.append(label)
    if decision.tab is not None:
        if decision.tab not in TAB_TAGS:
            raise ValueError(f"unknown tab {decision.tab!r}; expected one of {sorted(TAB_TAGS)}")
        added.append(TAB_TAGS[decision.tab])
    if decision.star:
        added.append("flagged")
    removed: List[str] = []
    if decision.tab is not None:
        # Gmail's tabs are exclusive: setting one drops the others. Say so here, so
        # lieer does not find a local/remote conflict on the old tab tag.
        removed.extend(t for t in TAB_TAGS.values() if t != TAB_TAGS[decision.tab])
    if decision.archive:
        removed.append("inbox")
    if decision.mark_as_read:
        removed.append("unread")
    return [f"+{encode_tag(t)}" for t in added] + [f"-{encode_tag(t)}" for t in removed]


def render_tag_line(decision: TagDecision) -> str:
    """The `notmuch tag --batch` line for one decision."""
    return " ".join(_tag_changes(decision)) + " -- " + quote_id_query(decision.message_id)


def render_comment(decision: TagDecision) -> str:
    """`# <category> <source> <subject>`, on one line (notmuch ignores it)."""
    subject = " ".join(decision.subject.replace("\x00", " ").split())
    return " ".join(part for part in ("#", decision.category, decision.source, subject) if part)


def render(decision: TagDecision) -> List[str]:
    """The comment line, then the tag line."""
    return [render_comment(decision), render_tag_line(decision)]
