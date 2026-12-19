"""'review-senders': the senders no sender rule covers yet, read from notmuch.

Run every few weeks. One entry per candidate rule key (an address on a
personal domain, else the registered domain), with a suggested category from
the category tags 'label' already gave that mail.

The default output (render_compact) is valid YAML: a summary comment, then
'  key: category  # 9/10 · "subject", ...' lines grouped by category, ready
to paste under sender_rules:, then the unsure senders (no suggestion, or
under SURE_SHARE agreement) commented out. --verbose prints the full list
instead: every message's subject, classification headers and
has_unsubscribe. --min-count hides the senders with fewer messages.

Both end with the rules whose recent mail disagrees (conflicts): the
sender_rules whose own category is on under SURE_SHARE of their tagged mail
in the window, commented out. A report only: no rule is ever changed.

Which mail: lieer's Maildir only (notmuch_mail.search), received in the
--since window, and either selected by extract.notmuch_query or already
carrying a category tag. That is the mail 'label' sees; sent mail and mail
archived by hand are left out.

The subjects are printed on the terminal only: nothing is logged and no file
is written.
"""

import json
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Sequence, TextIO

import pydash
import yaml

from .classify import sender_rule
from .errors import CLIError
from .headers import extract_address, extract_domain
from .label_config import LabelConfig
from .notmuch_mail import Record, search

DEFAULT_SINCE = "4weeks"
# A suggestion this share of the tagged mail agrees on is printed as a rule;
# below it, the sender goes in the commented-out unsure block.
SURE_SHARE = 0.8
# The compact output shows this many distinct subjects per sender, each cut
# at SUBJECT_WIDTH characters.
SUBJECTS = 3
SUBJECT_WIDTH = 50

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


def is_covered(sender: str, sender_rules: Mapping[str, str]) -> bool:
    """True when the address or the registered domain of sender is a sender_rules key."""
    address = extract_address(sender)
    domain = extract_domain(sender)
    return bool(address and address in sender_rules) or bool(domain and domain in sender_rules)


def covered_count(records: Iterable[Record], sender_rules: Mapping[str, str]) -> int:
    """How many of the records come from a sender that a rule covers."""
    return sum(1 for rec in records if is_covered(rec["from"], sender_rules))


def is_sure(entry: Entry) -> bool:
    """True when the entry has a suggestion that at least SURE_SHARE of its tagged mail agrees on."""
    if entry["suggested"] is None:
        return False
    top, tagged = (int(n) for n in entry["agreement"].split("/"))
    return bool(top >= SURE_SHARE * tagged)


def yaml_key(key: str) -> str:
    """key as a YAML mapping key: bare when YAML reads it back as itself, else quoted."""
    try:
        if yaml.safe_load(f"{key}: x") == {key: "x"}:
            return key
    except yaml.YAMLError:
        pass
    return json.dumps(key, ensure_ascii=False)


def short_subject(subject: str) -> str:
    """The subject in double quotes, cut at SUBJECT_WIDTH characters."""
    if len(subject) > SUBJECT_WIDTH:
        subject = subject[:SUBJECT_WIDTH] + "…"
    return json.dumps(subject, ensure_ascii=False)


def entry_line(entry: Entry) -> str:
    """One sender as 'key: category  # agreement · "subject", ...' (no indent, no '#').

    The comment gives the agreement, ' of <count>' when some mail has no
    category tag, the other categories of the split in parentheses, and up
    to SUBJECTS distinct subjects, each cut at SUBJECT_WIDTH characters. With
    no suggestion the value is left empty and the comment says why (a tie,
    or no category tag).
    """
    suggested = entry["suggested"]
    split: Dict[str, int] = entry["split"]
    if entry["agreement"] is None:
        why = "no category tag"
    else:
        why = ("" if suggested else "tie ") + entry["agreement"]
        tagged = int(entry["agreement"].split("/")[1])
        if tagged < entry["count"]:
            why += f" of {entry['count']}"
        others = [f"{c} {n}" for c, n in split.items() if c != suggested]
        if others:
            why += f" ({', '.join(others)})"
    subjects = pydash.uniq(s["subject"] for s in entry["samples"])[:SUBJECTS]
    value = f" {suggested}" if suggested else ""
    shown = ", ".join(short_subject(s) for s in subjects)
    return f"{yaml_key(entry['rule'])}:{value}  # {why} · {shown}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def render_compact(
    entries: Sequence[Entry],
    categories: Sequence[str],
    *,
    covered: int,
    total: int,
    hidden: int,
) -> str:
    """The default output: a summary comment, then the sure entries grouped by
    category (in the order of categories), indented to paste under
    sender_rules:, then the unsure entries commented out.

    entries are the printed ones (largest first); covered and total are the
    window's messages a rule covers and all of them; hidden is how many
    senders --min-count left out.
    """
    messages = sum(e["count"] for e in entries)
    summary = f"# {plural(len(entries), 'sender')}, {plural(messages, 'message')} without a rule"
    if hidden:
        summary += f" ({plural(hidden, 'sender')} hidden by --min-count)"
    summary += f". Rules cover {covered} of {plural(total, 'message')}"
    summary += f" ({round(100 * covered / total)}%)." if total else "."
    lines = [summary]

    sure = [e for e in entries if is_sure(e)]
    for category in categories:
        group = [e for e in sure if e["suggested"] == category]
        if group:
            lines.append(f"# {category}")
            lines += [f"  {entry_line(e)}" for e in group]

    unsure = [e for e in entries if not is_sure(e)]
    if unsure:
        lines.append(
            f"# ---- unsure: no category tag, or under {round(100 * SURE_SHARE)}% agreement ----"
        )
        lines += [f"#  {entry_line(e)}" for e in unsure]
    return "\n".join(lines) + "\n"


def conflicts(
    records: Iterable[Record],
    sender_rules: Mapping[str, str],
    categories: Sequence[str],
) -> List[Entry]:
    """The sender_rules whose mail in the window mostly carries other category tags.

    Each record goes to the rule that covers its sender (classify.sender_rule:
    the address before the domain). A rule is listed when its own category is
    on under SURE_SHARE of its category-tagged mail; a rule with no tagged
    mail is not. Each entry: {"rule", "category", "count", "tagged", "split"}
    (split as in suggest), largest count first.
    """
    order = {c: i for i, c in enumerate(categories)}
    by_rule: Dict[str, List[set[str]]] = {}
    for rec in records:
        match = sender_rule(rec["from"], sender_rules)
        if match:
            by_rule.setdefault(match[0], []).append(set(rec["tags"]) & order.keys())
    found = []
    for rule, tag_sets in by_rule.items():
        tagged = [t for t in tag_sets if t]
        category = sender_rules[rule]
        own = sum(1 for t in tagged if category in t)
        if tagged and own < SURE_SHARE * len(tagged):
            found.append({
                "rule": rule,
                "category": category,
                "count": len(tag_sets),
                "tagged": len(tagged),
                "split": suggest(tagged, categories)["split"],
            })
    return sorted(found, key=lambda e: -e["count"])


def conflict_line(entry: Entry) -> str:
    """One conflict as '# key: category  # recent: other n/tagged, ...'.

    The other categories of the split, largest first; the rule's own share
    is what is left of tagged.
    """
    others = [
        f"{c} {n}/{entry['tagged']}" for c, n in entry["split"].items() if c != entry["category"]
    ]
    return f"# {yaml_key(entry['rule'])}: {entry['category']}  # recent: {', '.join(others)}"


def render_conflicts(entries: Sequence[Entry]) -> str:
    """The commented-out conflicts section, or "" when there are none. Report
    only: nothing here changes a rule."""
    if not entries:
        return ""
    lines = ["# ---- rules whose recent mail disagrees (report only: no rule is changed) ----"]
    lines += [conflict_line(e) for e in entries]
    return "\n".join(lines) + "\n"


def run(
    config: LabelConfig,
    since: str,
    out: TextIO,
    *,
    min_count: int = 1,
    verbose: bool = False,
) -> None:
    """Print the senders with at least min_count messages on out: the compact
    rule lines, or with verbose the full YAML list (every sample, its headers
    and has_unsubscribe). Raises CLIError (BadSince, NotmuchError).
    """
    t = config.transform
    query = review_query(since, config.extract.notmuch_query, t.categories)
    records = list(search(query, None, config.extract.lieer_maildir))
    every = candidates(records, t.sender_rules, t.personal_domains, t.categories)
    shown = [e for e in every if e["count"] >= min_count]
    if verbose:
        # The YAML, then one blank line.
        out.write(yaml.dump(shown, default_flow_style=False, sort_keys=False, allow_unicode=True))
        out.write("\n")
    else:
        out.write(render_compact(
            shown, t.categories,
            covered=covered_count(records, t.sender_rules),
            total=len(records),
            hidden=len(every) - len(shown),
        ))
    out.write(render_conflicts(conflicts(records, t.sender_rules, t.categories)))
    out.flush()
