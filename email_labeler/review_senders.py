"""'review-senders': the senders no sender rule covers yet, read from notmuch.

Run every few weeks: it prints, as YAML, one entry per candidate rule key
(an address on a personal domain, else the registered domain), ranked by
count, with every message's subject, classification headers and
has_unsubscribe, and a suggested category from the category tags 'label'
already gave that mail. You pick a category and paste the key into
sender_rules.

Which mail: lieer's Maildir only (notmuch_mail.search), received in the
--since window, and either selected by extract.notmuch_query or already
carrying a category tag. That is the mail 'label' sees; sent mail and mail
archived by hand are left out.

The samples are printed on the terminal only: nothing is logged and no file
is written.
"""

from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Sequence, TextIO

import pydash
import yaml

from .errors import CLIError
from .headers import extract_address, extract_domain
from .label_config import LabelConfig
from .notmuch_mail import Record, search

DEFAULT_SINCE = "4weeks"

Entry = Dict[str, Any]


class BadSince(CLIError):
    """--since is not a single notmuch date term."""


def check_since(since: str) -> str:
    """Return since if it can go in date:<since>.. as one term, else raise BadSince.

    notmuch reads the date itself (4weeks, 30d, 2026-12-01); a date it cannot
    read fails there, as a NotmuchError.
    """
    if not since or any(c.isspace() or c in '"()' for c in since):
        raise BadSince(
            f"--since must be one notmuch date with no spaces, quotes or parentheses, "
            f"like 4weeks, 30d or 2026-12-01; got {since!r}"
        )
    return since


def review_query(since: str, notmuch_query: str, categories: Sequence[str]) -> str:
    """The notmuch query: the --since window, and the mail 'label' selects or has tagged."""
    window = f"date:{check_since(since)}.."
    if notmuch_query.strip() == "*":  # notmuch reads "*" only as a whole query
        return window
    tagged = " or ".join('tag:"' + c.replace('"', '""') + '"' for c in categories)
    return f"{window} and (({notmuch_query}) or {tagged})"


def candidates(
    records: Iterable[Record],
    sender_rules: Mapping[str, str],
    personal_domains: Iterable[str],
    categories: Sequence[str],
) -> List[Entry]:
    """Group records by rule key, minus the senders a rule covers; largest first.

    A sender is covered when its address or its registered domain is a
    sender_rules key. The key is the address on a personal domain (every
    sender there is a different person), else the domain. Equal counts keep
    the order of the records (notmuch: newest first). Each entry also has
    suggested, agreement and split (see suggest), from the records' tags.
    """
    known_addresses = {k for k in sender_rules if "@" in k}
    known_domains = set(sender_rules) - known_addresses
    personal = set(personal_domains)

    rows = []
    for rec in records:
        domain = extract_domain(rec["from"])
        address = extract_address(rec["from"])
        if not domain or domain in known_domains or address in known_addresses:
            continue
        rows.append({
            "rule": address if domain in personal and address else domain,
            "subject": rec["subject"],
            "headers": rec["headers"],
            "has_unsubscribe": rec["has_unsubscribe"],
            "tags": rec["tags"],
        })

    grouped: Dict[str, List[Dict[str, Any]]] = pydash.group_by(rows, "rule")
    # Every message, no cap: recruiters and the like are told apart by their subjects.
    return [
        {
            "rule": rule,
            "count": len(items),
            **suggest((i["tags"] for i in items), categories),
            "samples": [
                {
                    "subject": i["subject"],
                    "headers": i["headers"],
                    "has_unsubscribe": i["has_unsubscribe"],
                }
                for i in items
            ],
        }
        for rule, items in sorted(grouped.items(), key=lambda x: -len(x[1]))
    ]


def suggest(tag_sets: Iterable[Iterable[str]], categories: Sequence[str]) -> Entry:
    """The suggested category of one sender, from the category tags of its mail.

    tag_sets holds the notmuch tags of each message. Returns {"suggested",
    "agreement", "split"}: split counts the messages that carry each category
    tag, largest first, ties in the order of categories; agreement is
    "<top count>/<messages with any category tag>"; suggested is the top
    category. Mail with no category tag does not count. No tagged mail:
    suggested and agreement are None, split is empty. A tie at the top:
    suggested is None (you choose), agreement still gives the top count.
    """
    order = {c: i for i, c in enumerate(categories)}
    tagged = [set(tags) & order.keys() for tags in tag_sets]
    tagged = [t for t in tagged if t]
    counts = Counter(c for t in tagged for c in t)
    split = dict(sorted(counts.items(), key=lambda kv: (-kv[1], order[kv[0]])))
    if not split:
        return {"suggested": None, "agreement": None, "split": {}}
    ranked = list(split.items())
    top, top_count = ranked[0]
    tie = len(ranked) > 1 and ranked[1][1] == top_count
    return {
        "suggested": None if tie else top,
        "agreement": f"{top_count}/{len(tagged)}",
        "split": split,
    }


def run(config: LabelConfig, since: str, out: TextIO) -> None:
    """Print the candidates as YAML on out. Raises CLIError (BadSince, NotmuchError)."""
    t = config.transform
    query = review_query(since, config.extract.notmuch_query, t.categories)
    records = search(query, None, config.extract.lieer_maildir)
    result = candidates(records, t.sender_rules, t.personal_domains, t.categories)
    # The YAML, then one blank line.
    out.write(yaml.dump(result, default_flow_style=False, sort_keys=False, allow_unicode=True))
    out.write("\n")
    out.flush()
