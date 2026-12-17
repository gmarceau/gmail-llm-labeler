"""A small synthetic mail corpus and a throwaway notmuch database built from it.

Layout under the mail root (notmuch's database.path), modeled on the real
/opt/mail: lieer keeps its Maildir at <root>/<account>.gmail/mail and names
each file '<gmail id>:2,<flags>'. A second Maildir stands for mail lieer does
not own (the LinkedIn Maildir in real life), which the labeler must never
touch.

    <root>/test.gmail/mail/{cur,new,tmp}   lieer's Maildir
    <root>/linkedin/{cur,new,tmp}          another Maildir, outside lieer's path
    <root>/.notmuch                        the database

Each CorpusMessage says what case it covers (`role`) and the category the
fake LLM should answer for it (`llm_category`; None when the LLM must not be
asked: a sender-rule hit, an already-categorized message, mail outside the
lieer path). Golden tests key on CORPUS's keys.

Nothing here is real mail: every address uses a reserved or made-up domain,
except the well-known freemail and newsletter platforms the sender rules and
personal_domains are about (gmail.com, substack.com, linkedin.com).
"""

import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.message import EmailMessage
from email.utils import format_datetime
from pathlib import Path
from typing import Dict, List, Mapping, Set, Tuple

import pytest
from plumbum import local
from plumbum.commands.base import BaseCommand
from plumbum.commands.processes import CommandNotFound

from tests.helpers.env import setenv

LIEER_ACCOUNT = "test.gmail"
OTHER_MAILDIR = "linkedin"
ME = "Test User <me@example.test>"

_NOTMUCH_CANDIDATES = ("/opt/homebrew/bin/notmuch", "/usr/local/bin/notmuch", "/usr/bin/notmuch")


def notmuch_binary() -> str | None:
    """Path to notmuch, or None. Looks past a PATH that omits Homebrew."""
    try:
        return str(local.which("notmuch"))
    except CommandNotFound:
        pass
    for candidate in _NOTMUCH_CANDIDATES:
        if os.access(candidate, os.X_OK):
            return candidate
    return None


@dataclass(frozen=True)
class CorpusMessage:
    role: str
    message_id: str  # without angle brackets, as notmuch prints it
    gmail_id: str | None  # None when the file name carries no gmail id
    sender: str
    subject: str
    body: str
    date: datetime
    llm_category: str | None
    extra_headers: Tuple[Tuple[str, str], ...] = ()
    # (maildir, file name) pairs; maildir is "lieer" or "other"
    files: Tuple[Tuple[str, str], ...] = ()
    # tags added after `notmuch new` (new mail gets inbox + unread); "-inbox" removes one
    tags: Tuple[str, ...] = ()


def _d(day: int, hour: int = 9) -> datetime:
    return datetime(2026, 11, day, hour, 0, tzinfo=UTC)


_BULK = (
    ("List-Unsubscribe", "<https://example.invalid/unsub>"),
    ("List-Unsubscribe-Post", "List-Unsubscribe=One-Click"),
    ("Precedence", "bulk"),
)

CORPUS: Dict[str, CorpusMessage] = {
    "personal": CorpusMessage(
        role="inside lieer, personal mail from a freemail friend; LLM says main",
        message_id="personal@corpus.test",
        gmail_id="19a0000000000001",
        sender="Alice Friend <alice.friend@gmail.com>",
        subject="Dinner Saturday?",
        body="Hi! Are you free for dinner on Saturday? We could try the new place.\n-- Alice\n",
        date=_d(2),
        llm_category="main",
        files=(("lieer", "19a0000000000001:2,"),),
    ),
    "cold_outreach": CorpusMessage(
        role="inside lieer, recruiter at an unruled company domain; LLM says cold-outreach",
        message_id="cold-outreach@corpus.test",
        gmail_id="19a0000000000002",
        sender="Jordan Recruiter <jordan@talentbridge-partners.example>",
        subject="Head of Engineering opportunity at a Series A startup",
        body=(
            "Hi,\n\nI came across your background and an opportunity made me think of you.\n"
            "We are a Series A stealth startup backed by top VCs. Open to a brief chat?\n\n"
            "Jordan\n"
        ),
        date=_d(3),
        llm_category="cold-outreach",
        files=(("lieer", "19a0000000000002:2,"),),
    ),
    "already_categorized": CorpusMessage(
        role="inside lieer, already carries a category tag (newsletter); must be skipped",
        message_id="already-categorized@corpus.test",
        gmail_id="19a0000000000003",
        sender="Weekly Digest <digest@weekly-digest.example>",
        subject="This week in review",
        body="Here is what happened this week.\n",
        date=_d(4),
        llm_category=None,
        extra_headers=_BULK + (("List-Id", "<weekly.digest.example>"),),
        files=(("lieer", "19a0000000000003:2,S"),),
        tags=("newsletter",),
    ),
    "sender_rule": CorpusMessage(
        role="inside lieer, known-sender rule hit (substack.com -> newsletter); no LLM call",
        message_id="sender-rule@corpus.test",
        gmail_id="19a0000000000004",
        sender="Some Writer <somewriter@substack.com>",
        subject="New post: notes on gardening",
        body="A new post is out. Read it on the web.\n",
        date=_d(5),
        llm_category=None,
        extra_headers=_BULK,
        files=(("lieer", "19a0000000000004:2,"),),
    ),
    "tab_routed": CorpusMessage(
        role="inside lieer, promotional bulk mail; LLM says marketing, routed to a tab",
        message_id="tab-routed@corpus.test",
        gmail_id="19a0000000000005",
        sender="Shop Deals <deals@shop-deals.example>",
        subject="48-hour sale: 30% off everything",
        body="Don't miss our biggest sale of the season. Shop now!\n",
        date=_d(6),
        llm_category="marketing",
        extra_headers=_BULK + (("Feedback-ID", "campaign42:shop-deals:example"),),
        files=(("lieer", "19a0000000000005:2,"),),
    ),
    "transaction": CorpusMessage(
        role="inside lieer, automated order receipt; LLM says transaction",
        message_id="transaction@corpus.test",
        gmail_id="19a0000000000006",
        sender="Orders <orders@store-receipts.example>",
        subject="Your receipt for order #12345",
        body="Thanks for your order. Your receipt is attached. Total: $42.00\n",
        date=_d(7),
        llm_category="transaction",
        files=(("lieer", "19a0000000000006:2,S"),),
    ),
    "two_files": CorpusMessage(
        role="one message, two files: one in lieer's Maildir, one copy outside it",
        message_id="two-files@corpus.test",
        gmail_id="19a0000000000007",
        sender="Bob Colleague <bob.colleague@gmail.com>",
        subject="Notes from today",
        body="Here are my notes from the meeting today.\n",
        date=_d(8),
        llm_category="main",
        files=(("lieer", "19a0000000000007:2,"), ("other", "1764900000.M7P1.corpus:2,")),
    ),
    "bad_filename": CorpusMessage(
        role="inside lieer's Maildir but the file name has no ':2,' (no gmail id)",
        message_id="bad-filename@corpus.test",
        gmail_id=None,
        sender="Carol Neighbor <carol.neighbor@gmail.com>",
        subject="Package left at my door",
        body="Your package was delivered to my door by mistake, come grab it.\n",
        date=_d(9),
        llm_category="main",
        files=(("lieer", "not-a-lieer-name.eml"),),
    ),
    "outside_lieer": CorpusMessage(
        role="only in the other Maildir (LinkedIn); must never be classified or tagged",
        message_id="outside-lieer@corpus.test",
        gmail_id=None,
        sender="LinkedIn <messages-noreply@linkedin.com>",
        subject="You appeared in 5 searches this week",
        body="See who's looking at your profile.\n",
        date=_d(10),
        llm_category=None,
        extra_headers=_BULK,
        files=(("other", "1764990000.M9P1.corpus:2,"),),
    ),
}


def render(msg: CorpusMessage) -> bytes:
    em = EmailMessage()
    em["From"] = msg.sender
    em["To"] = ME
    em["Subject"] = msg.subject
    em["Date"] = format_datetime(msg.date)
    em["Message-ID"] = f"<{msg.message_id}>"
    for name, value in msg.extra_headers:
        em[name] = value
    em.set_content(msg.body)
    return em.as_bytes()


@dataclass
class NotmuchCorpus:
    """A throwaway notmuch database built from CORPUS."""

    root: Path  # notmuch database.path (the mail root)
    config_path: Path  # what NOTMUCH_CONFIG points at
    binary: str
    lieer_maildir: Path = field(init=False)
    other_maildir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.lieer_maildir = self.root / LIEER_ACCOUNT / "mail"
        self.other_maildir = self.root / OTHER_MAILDIR

    def run(self, *args: str, input: str | None = None) -> str:
        """Run notmuch against this database; return stdout, raise on failure."""
        cmd: BaseCommand = local[self.binary][args]
        if input is not None:
            cmd = cmd << input
        with local.env(NOTMUCH_CONFIG=str(self.config_path)):
            for var in ("NOTMUCH_DATABASE", "NOTMUCH_PROFILE"):
                if var in local.env:
                    del local.env[var]
            code, out, err = cmd.run(retcode=None)
        if code != 0:
            raise RuntimeError(f"notmuch {' '.join(args)} failed ({code}): {err}")
        return str(out)

    def message_files(self, key: str) -> List[Path]:
        out = self.run("search", "--output=files", f"id:{CORPUS[key].message_id}")
        return sorted(Path(line) for line in out.splitlines() if line)

    def tags(self, key: str) -> Set[str]:
        out = self.run("search", "--output=tags", f"id:{CORPUS[key].message_id}")
        return set(out.split())


def build_notmuch_corpus(
    base: Path, binary: str, messages: Mapping[str, CorpusMessage] = CORPUS
) -> NotmuchCorpus:
    """Write the corpus Maildirs and a notmuch config under base, index them.

    messages defaults to CORPUS; a test may pass its own (NotmuchCorpus.tags
    and message_files look keys up in CORPUS, so use run() for those).

    The caller must point NOTMUCH_CONFIG at the returned config_path for any
    code under test that runs notmuch itself (the conftest fixture does).
    """
    root = base / "mail"
    config_path = base / "notmuch-config"
    db = NotmuchCorpus(root=root, config_path=config_path, binary=binary)
    for maildir in (db.lieer_maildir, db.other_maildir):
        for sub in ("cur", "new", "tmp"):
            (maildir / sub).mkdir(parents=True, exist_ok=True)

    config_path.write_text(
        "[database]\n"
        f"path={root}\n"
        "[user]\n"
        "name=Test User\n"
        "primary_email=me@example.test\n"
        "[new]\n"
        "tags=unread;inbox;\n"
        "ignore=\n"
        "[search]\n"
        "exclude_tags=deleted;spam;\n"
        "[maildir]\n"
        "synchronize_flags=true\n"
    )

    dirs = {"lieer": db.lieer_maildir, "other": db.other_maildir}
    for msg in messages.values():
        data = render(msg)
        for where, name in msg.files:
            (dirs[where] / "cur" / name).write_bytes(data)

    db.run("new", "--quiet")
    batch = "".join(
        f"{' '.join(t if t[0] in '+-' else '+' + t for t in msg.tags)} -- id:{msg.message_id}\n"
        for msg in messages.values()
        if msg.tags
    )
    if batch:
        db.run("tag", "--batch", input=batch)
    return db


def point_notmuch_at(db: NotmuchCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the code under test at db for one test, then check it: the
    database that notmuch opens, with the environment that code sees, is under
    tmp_path. So the real database is never touched."""
    setenv(monkeypatch, "NOTMUCH_CONFIG", str(db.config_path))
    setenv(monkeypatch, "NOTMUCH_DATABASE", None)
    setenv(monkeypatch, "NOTMUCH_PROFILE", None)
    configured = Path(local[db.binary]("config", "get", "database.path").strip()).resolve()
    assert configured.is_relative_to(tmp_path.resolve()), configured
