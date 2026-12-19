"""'review-senders': the senders no sender rule covers yet, read from notmuch.

Run every few weeks. One entry per candidate rule key (an address on a
personal domain, else the registered domain), with a suggested category from
the category tags 'label' already gave that mail.

The default output (render_compact) is valid YAML: a summary comment, a
comment saying these are new rules to add (existing rules are kept), then
'  key: category  # 9/10 · "subject", ...' lines grouped by category, ready
to paste under sender_rules:, then the unsure senders (no suggestion, or
under SURE_SHARE agreement) commented out. --verbose prints the full list
instead: every message's subject, classification headers and
has_unsubscribe. --min-count hides the senders with fewer messages.

Both end with the rules whose recent mail disagrees (conflicts): the
sender_rules whose own category is on under SURE_SHARE of their tagged mail
in the window, commented out. A report only: no rule is ever changed. The
default output without --write then ends with one comment line on how many
rules --write would add, and the command (render_write_hint).

Which mail: lieer's Maildir only (notmuch_mail.search), received in the
--since window, and either selected by extract.notmuch_query or already
carrying a category tag. That is the mail 'label' sees; sent mail and mail
archived by hand are left out.

The subjects are printed on the terminal only: nothing is logged. No file
is written, except with --write (write_rules): the senders that the review:
config block's thresholds call confident are appended, as one dated batch, at
the end of the sender_rules: mapping of the sender_rules_file. The rest of the
file stays byte for byte; existing rules are never changed.
"""

import difflib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, TextIO

import pydash
import yaml

from .classify import sender_rule
from .errors import CLIError
from .headers import extract_address, extract_domain
from .label_config import (
    LabelConfig,
    LabelFile,
    LabelReview,
    load_label_file,
    sender_rules_file_path,
)
from .notmuch_mail import Record, search

DEFAULT_SINCE = "4weeks"
# A suggestion this share of the tagged mail agrees on is printed as a rule;
# below it, the sender goes in the commented-out unsure block.
SURE_SHARE = 0.8
# The compact output shows this many distinct subjects per sender, each cut
# at SUBJECT_WIDTH characters.
SUBJECTS = 3
SUBJECT_WIDTH = 50
# The second line of the default output: the rules are to add, not a new set.
ADDITIONS_ONLY = (
    "# New rules only, for senders no rule covers: add them under sender_rules:. "
    "Your existing rules are kept."
)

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
    lines = [summary, ADDITIONS_ONLY] if entries else [summary]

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


def render_write_hint(writable_count: int, any_sure: bool, review: LabelReview) -> str:
    """The last line of the default output, when --write is not given: how
    many rules --write would add (writable_count, from writable() on every
    sender, --min-count or not) and the command. When it would add none but
    some sender is sure: why not, in one line. No sure sender: "" (nothing
    to suggest)."""
    needs = (
        f"at least {plural(review.write_min_messages, 'message')} and "
        f"{round(100 * review.write_min_agreement)}% agreement"
    )
    if writable_count:
        return (
            f"# --write would add {writable_count} of these rules ({needs}): "
            "run the same command with --write (gmail-llm review-senders --write, "
            "or task review-senders -- --write). It keeps a .bak and prints the diff.\n"
        )
    if any_sure:
        return (
            f"# --write would add none of these: it needs {needs} "
            "(the review: block of the config).\n"
        )
    return ""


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


class CannotWrite(CLIError):
    """--write cannot add the rules: no sender_rules_file, a sender_rules:
    that is not a block mapping, or a new text that does not load back as the
    old rules plus the new ones. The file is left as it was."""


def writable(entries: Iterable[Entry], min_agreement: float, min_messages: int) -> List[Entry]:
    """The entries --write adds: a suggestion that at least min_agreement of
    the sender's category-tagged mail agrees on, and at least min_messages
    messages in the window. Order kept."""
    found = []
    for e in entries:
        if e["suggested"] is None or e["count"] < min_messages:
            continue
        top, tagged = (int(n) for n in e["agreement"].split("/"))
        if top >= min_agreement * tagged:
            found.append(e)
    return found


def render_batch(
    entries: Sequence[Entry], categories: Sequence[str], day: date, indent: str = "  "
) -> str:
    """The batch --write appends, one line each, every line starting with indent:

        # ---- <day> review-senders batch ----
        # <category>                    (in the order of categories)
        key: category  # <agreement>    (in the order of entries)
    """
    lines = [f"# ---- {day.isoformat()} review-senders batch ----"]
    for category in categories:
        group = [e for e in entries if e["suggested"] == category]
        if group:
            lines.append(f"# {category}")
            lines += [f"{yaml_key(e['rule'])}: {category}  # {e['agreement']}" for e in group]
    return "".join(f"{indent}{line}\n" for line in lines)


# sender_rules: as a top-level key, and what follows it on its line.
_RULES_KEY = re.compile(r"^sender_rules:(.*)$")
# A line at column 0 that is not blank and not a comment: the next top-level key.
_TOP_LEVEL = re.compile(r"^[^\s#]")
_INDENT = re.compile(r"^([ ]+)[^\s#]")


def append_batch(
    text: str, entries: Sequence[Entry], categories: Sequence[str], day: date
) -> str:
    """text (a sender_rules_file) with the batch of entries inserted after the
    last indented line of its sender_rules: block mapping, in that block's
    indent (two spaces when it has none). Every other byte stays. With no
    sender_rules: key, a new one goes at the end. Raises CannotWrite when
    sender_rules: has a value on its own line (a flow mapping like {}).
    """
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    keys = [(i, m) for i, line in enumerate(lines) if (m := _RULES_KEY.match(line))]
    if not keys:
        return "".join(lines) + "sender_rules:\n" + render_batch(entries, categories, day)

    header, match = keys[0]
    rest = match.group(1).strip()
    if rest and not rest.startswith("#"):
        raise CannotWrite(
            "sender_rules: is not a block mapping (it has a value on its own line); "
            "write it as one key per line to use --write"
        )
    end = next(
        (i for i in range(header + 1, len(lines)) if _TOP_LEVEL.match(lines[i])), len(lines)
    )
    block = range(header + 1, end)
    last = max((i for i in block if lines[i].strip() and lines[i][0].isspace()), default=header)
    indent = next((m.group(1) for i in block if (m := _INDENT.match(lines[i]))), "  ")
    batch = render_batch(entries, categories, day, indent)
    return "".join(lines[: last + 1]) + batch + "".join(lines[last + 1:])


def write_rules(
    loaded: LabelFile,
    config_path: str | None,
    entries: Sequence[Entry],
    out: TextIO,
    day: date,
) -> None:
    """--write: append the writable entries to the sender_rules_file.

    Checks that the new text, read with the same config (load_label_file), gives
    the old rules plus the new ones and nothing else; writes <file>.bak; prints
    the unified diff on out; replaces the file in one step. No writable entry:
    says so on out, writes nothing. Raises CannotWrite (no sender_rules_file,
    or a text that does not check out) or misty_config.ConfigError, and the
    file is left as it was.
    """
    rules_file = sender_rules_file_path(loaded, config_path)
    if rules_file is None:
        raise CannotWrite(
            "--write needs transform.sender_rules_file: the rules are inline in the config, "
            "and --write does not edit the config"
        )
    review = loaded.review
    chosen = writable(entries, review.write_min_agreement, review.write_min_messages)
    if not chosen:
        out.write(
            "review-senders --write: no sender has at least "
            f"{plural(review.write_min_messages, 'message')} and "
            f"{round(100 * review.write_min_agreement)}% agreement; "
            "nothing written\n"
        )
        return

    path = Path(str(rules_file))
    old_text = path.read_text(encoding="utf-8")
    categories = loaded.pipeline.transform.categories
    new_text = append_batch(old_text, chosen, categories, day)
    old_rules = dict(loaded.pipeline.transform.sender_rules)
    wanted = {**old_rules, **{e["rule"]: e["suggested"] for e in chosen}}
    got = load_label_file(config_path, sender_rules_text=new_text).pipeline.transform.sender_rules
    if dict(got) != wanted:
        raise CannotWrite(
            f"the new text of {path} does not read back as its rules plus the "
            f"{plural(len(chosen), 'new rule')} (is sender_rules: in it twice?); nothing written"
        )

    shutil.copy2(path, f"{path}.bak")
    out.writelines(difflib.unified_diff(
        old_text.splitlines(keepends=True), new_text.splitlines(keepends=True),
        str(path), str(path),
    ))
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(new_text)
        shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    out.write(
        f"review-senders --write: added {plural(len(chosen), 'rule')} to {path} "
        f"(backup: {path}.bak)\n"
    )


def run(
    loaded: LabelFile,
    since: str,
    out: TextIO,
    *,
    min_count: int = 1,
    verbose: bool = False,
    write: bool = False,
    config_path: str | None = None,
    today: date | None = None,
) -> None:
    """Print the senders with at least min_count messages on out: the compact
    rule lines, or with verbose the full YAML list (every sample, its headers
    and has_unsubscribe). With write, then append the confident ones to the
    sender_rules_file (write_rules; config_path is the --config file loaded,
    today dates the batch, default the local date). Raises CLIError
    (BadSince, NotmuchError, CannotWrite).
    """
    config: LabelConfig = loaded.pipeline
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
    if write:
        write_rules(loaded, config_path, every, out, today or date.today())
    elif not verbose:
        review = loaded.review
        ready = writable(every, review.write_min_agreement, review.write_min_messages)
        out.write(render_write_hint(len(ready), any(is_sure(e) for e in shown), review))
    out.flush()
