"""Read mail through notmuch, scoped to lieer's Maildir; write tags back.

search() runs the notmuch binary and parses each message file with the
standard library. It never writes a tag; apply() is the only writer. Only mail under lieer's Maildir is
returned: other Maildirs in the same notmuch database (a LinkedIn Maildir,
say) are never read.

Messages are identified by their notmuch message id, not by a Gmail id taken
from the file name.
"""

import json
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from typing import Any, Dict, Iterable, List

from plumbum import local
from plumbum.commands.base import BaseCommand
from plumbum.commands.processes import CommandNotFound
from plumbum.path import LocalPath

from .errors import CLIError
from .headers import CLASSIFICATION_HEADER_NAMES

Record = Dict[str, Any]


class NotmuchError(CLIError, RuntimeError):
    """notmuch is missing or failed, or a message file cannot be read."""


def check_lieer_maildir(value: str) -> str:
    """Return value, normalized, if it is a usable lieer Maildir path, else
    raise ValueError.

    The path is relative to notmuch's database.path (e.g. "me.gmail/mail"). It
    goes inside a quoted path: term, so it may not hold quotes or globs. It is
    joined to a base folder and taken relative to it again: a value that climbs
    out of the base keeps a "..", one that names the base itself is empty.
    """
    base = local.cwd
    relative = local.path(base, value).relative_to(base)
    if (
        not value
        or value.startswith("/")
        or not relative.parts
        or ".." in relative.parts
        or any(c in value for c in '"*?[]\n')
    ):
        raise ValueError(
            f"lieer_maildir must be a plain path relative to notmuch's database.path, "
            f"like 'me.gmail/mail'; got {value!r}"
        )
    return str(relative)


def notmuch_root() -> LocalPath:
    """notmuch's database.path, the mail root. Raises NotmuchError."""
    # notmuch reads a relative database.path from $HOME; joined after "~", an
    # absolute one replaces it.
    return local.path("~", _notmuch("config", "get", "database.path").strip())


def search(query: str, limit: int | None, lieer_maildir: str) -> List[Record]:
    """Messages matching query inside lieer's Maildir, newest first.

    Each record has the keys: id (the notmuch message id), subject, from, to,
    date (the raw Date header), body (HTML preferred over plain text), headers
    (the classification headers, lowercase names), has_unsubscribe, tags (the
    message's notmuch tags, sorted); plus path, the file read.

    limit counts messages; None means no limit. When a message has several
    files, the first by name inside lieer's Maildir is read.

    Raises NotmuchError if notmuch is missing or fails, or if a file cannot be
    read; nothing is returned in that case.
    """
    lieer_maildir = check_lieer_maildir(lieer_maildir)
    if not query.strip():
        raise ValueError("query is empty; use '*' for all mail in lieer's Maildir")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be a positive number or None; got {limit}")

    lieer_dir = notmuch_root() / lieer_maildir
    scope = f'path:"{lieer_maildir}/**"'
    # notmuch reads "*" as "all mail" only when it is the whole query.
    scoped = scope if query.strip() == "*" else f"{scope} and ({query})"

    args = ["search", "--output=messages", "--format=text0", "--sort=newest-first"]
    if limit is not None:
        args.append(f"--limit={limit}")
    ids = [item.removeprefix("id:") for item in _split0(_notmuch(*args, "--", scoped))]

    found = _files_and_tags(ids)
    records = []
    for message_id in ids:
        files, tags = found.get(message_id, ([], []))
        path = _lieer_file(message_id, files, lieer_dir)
        records.append({**_read(message_id, path), "tags": tags})
    return records


def apply(lines: Iterable[str]) -> None:
    """Feed lines (from tag_lines.render) to 'notmuch tag --batch'.

    Lines starting with '#' are comments; notmuch ignores them. No lines, no
    run. Raises NotmuchError if notmuch is missing or exits non-zero; there is
    no retry here: the message keeps no category tag, so the next run picks it
    up again.
    """
    batch = "".join(line + "\n" for line in lines)
    if batch:
        _notmuch("tag", "--batch", input=batch)


# How many messages one 'notmuch show' asks for: one run for a few weeks of
# mail, and a command line well under the system's limit.
SHOW_CHUNK = 1000


def _files_and_tags(ids: List[str]) -> Dict[str, tuple[List[str], List[str]]]:
    """{message id: (its files, its sorted tags)}, from one 'notmuch show' per
    SHOW_CHUNK ids, instead of two notmuch runs per message (each run opens
    the database). --exclude=false: an id that search found comes back even
    when it carries a tag of search.exclude_tags. Raises NotmuchError."""
    found: Dict[str, tuple[List[str], List[str]]] = {}
    for start in range(0, len(ids), SHOW_CHUNK):
        terms = " or ".join(_id_term(i) for i in ids[start:start + SHOW_CHUNK])
        out = _notmuch(
            "show", "--format=json", "--body=false", "--entire-thread=false",
            "--exclude=false", "--", terms,
        )
        try:
            threads = json.loads(out)
        except ValueError as e:
            raise NotmuchError(f"notmuch show gave output that is not JSON: {e}") from e
        for msg in _messages(threads):
            files = msg.get("filename", [])
            found[msg["id"]] = (
                [files] if isinstance(files, str) else list(files),
                sorted(msg.get("tags", [])),
            )
    return found


def _messages(node: Any) -> Iterable[Dict[str, Any]]:
    """Every message in notmuch show's JSON (threads of [message, replies] pairs)."""
    if isinstance(node, dict):
        if "id" in node:
            yield node
    elif isinstance(node, list):
        for item in node:
            yield from _messages(item)


def _lieer_file(message_id: str, filenames: Iterable[str], lieer_dir: LocalPath) -> LocalPath:
    files = sorted(local.path(f) for f in filenames)
    inside = [f for f in files if f.is_relative_to(lieer_dir)]
    if not inside:
        raise NotmuchError(
            f"message {message_id!r} has no file under {lieer_dir}: {[str(f) for f in files]}"
        )
    return inside[0]


def _read(message_id: str, path: LocalPath) -> Record:
    try:
        msg = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
        assert isinstance(msg, EmailMessage)
        headers = {
            name: str(msg[name]) for name in CLASSIFICATION_HEADER_NAMES if msg[name] is not None
        }
        body = _body(msg)
    except Exception as e:
        raise NotmuchError(f"cannot read message {message_id!r} from {path}: {e}") from e

    return {
        "id": message_id,
        "subject": str(msg["subject"] or ""),
        "from": str(msg["from"] or ""),
        "to": str(msg["to"] or ""),
        "date": str(msg["date"] or ""),
        "body": body,
        "headers": headers,
        "has_unsubscribe": "unsubscribe" in body.lower() or "list-unsubscribe" in headers,
        "path": str(path),
    }


def _body(msg: EmailMessage) -> str:
    part = msg.get_body(preferencelist=("html", "plain"))
    if part is None:
        return ""
    try:
        return str(part.get_content())
    except (LookupError, UnicodeError):
        # Unknown or wrong charset: keep what decodes.
        payload = part.get_payload(decode=True)
        return payload.decode("utf-8", errors="ignore") if isinstance(payload, bytes) else ""


def _id_term(message_id: str) -> str:
    return 'id:"' + message_id.replace('"', '""') + '"'


def _split0(out: str) -> List[str]:
    return [item for item in out.split("\0") if item]


def _notmuch(*args: str, input: str | None = None) -> str:
    try:
        cmd: BaseCommand = local["notmuch"][args]
    except CommandNotFound:
        raise NotmuchError("notmuch not found on PATH") from None
    if input is not None:
        cmd = cmd << input
    code, out, err = cmd.run(retcode=None)
    if code != 0:
        raise NotmuchError(f"notmuch {' '.join(args)} failed (exit {code}): {err.strip()}")
    return str(out)
