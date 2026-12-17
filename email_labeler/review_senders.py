"""'review-senders': the senders no sender rule covers yet, read from notmuch.

Run every few weeks: it prints, as YAML, one entry per candidate rule key
(an address on a personal domain, else the registered domain), ranked by
count, with every message's subject, classification headers and
has_unsubscribe. You pick a category and paste the key into sender_rules.

Which mail: lieer's Maildir only (notmuch_mail.search), received in the
--since window, and either selected by extract.notmuch_query or already
carrying a category tag. That is the mail 'label' sees; sent mail and mail
archived by hand are left out.

The samples are printed on the terminal only: nothing is logged and no file
is written.
"""

from typing import Any, Dict, Iterable, List, Mapping, Sequence, TextIO

import pydash
import yaml

from .errors import CLIError
from .gmail_utils import extract_address, extract_domain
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
) -> List[Entry]:
    """Group records by rule key, minus the senders a rule covers; largest first.

    A sender is covered when its address or its registered domain is a
    sender_rules key. The key is the address on a personal domain (every
    sender there is a different person), else the domain. Equal counts keep
    the order of the records (notmuch: newest first).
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
        })

    grouped: Dict[str, List[Dict[str, Any]]] = pydash.group_by(rows, "rule")
    # Every message, no cap: recruiters and the like are told apart by their subjects.
    return [
        {
            "rule": rule,
            "count": len(items),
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


def run(config: LabelConfig, since: str, out: TextIO) -> None:
    """Print the candidates as YAML on out. Raises CLIError (BadSince, NotmuchError)."""
    t = config.transform
    query = review_query(since, config.extract.notmuch_query, t.categories)
    records = search(query, None, config.extract.lieer_maildir)
    result = candidates(records, t.sender_rules, t.personal_domains)
    # As print() did before: the YAML, then one blank line.
    out.write(yaml.dump(result, default_flow_style=False, sort_keys=False, allow_unicode=True))
    out.write("\n")
    out.flush()
