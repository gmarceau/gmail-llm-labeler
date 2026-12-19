"""notmuch_mail.search: read mail from notmuch, scoped to lieer's Maildir.

Integration tests run the real notmuch on the throwaway corpus database
(tests/helpers/corpus.py). Only 'notmuch missing' and 'notmuch fails' are
faked: the first by a PATH with no notmuch on it, the second by a stand-in
script named notmuch.
"""

from pathlib import Path
from typing import Any, Iterable, List, Mapping, Set

import pytest

from email_labeler.label_config import DEFAULT_NOTMUCH_QUERY
from email_labeler.notmuch_mail import NotmuchError, search
from tests.helpers.corpus import CORPUS, LIEER_ACCOUNT, NotmuchCorpus
from tests.helpers.env import set_local_env

LIEER = f"{LIEER_ACCOUNT}/mail"
DEFAULT_QUERY = DEFAULT_NOTMUCH_QUERY

pytestmark = pytest.mark.notmuch


def _ids(records: Iterable[Mapping[str, Any]]) -> List[str]:
    return [r["id"] for r in records]


def _ids_of(*keys: str) -> Set[str]:
    return {CORPUS[k].message_id for k in keys}


def test_search_never_returns_mail_outside_lieers_maildir(notmuch_db: NotmuchCorpus) -> None:
    records = search("*", limit=None, lieer_maildir=LIEER)
    ids = set(_ids(records))
    assert CORPUS["outside_lieer"].message_id not in ids
    assert ids == {m.message_id for k, m in CORPUS.items() if k != "outside_lieer"}
    for r in records:
        assert Path(r["path"]).is_relative_to(notmuch_db.lieer_maildir)


def test_default_query_skips_already_categorized_mail(notmuch_db: NotmuchCorpus) -> None:
    ids = set(_ids(search(DEFAULT_QUERY, limit=None, lieer_maildir=LIEER)))
    assert CORPUS["already_categorized"].message_id not in ids
    assert ids == {
        m.message_id
        for k, m in CORPUS.items()
        if k not in ("already_categorized", "outside_lieer")
    }


def test_default_query_skips_the_excluded_labels(notmuch_db: NotmuchCorpus) -> None:
    notmuch_db.run("tag", "+CHAOC", "--", f"id:{CORPUS['personal'].message_id}")
    notmuch_db.run("tag", "+paton-family", "--", f"id:{CORPUS['transaction'].message_id}")
    ids = set(_ids(search(DEFAULT_QUERY, limit=None, lieer_maildir=LIEER)))
    assert not ids & _ids_of("personal", "transaction")


def test_message_with_two_files_comes_once_from_lieers_file(notmuch_db: NotmuchCorpus) -> None:
    records = search("*", limit=None, lieer_maildir=LIEER)
    mine = [r for r in records if r["id"] == CORPUS["two_files"].message_id]
    assert len(mine) == 1
    assert Path(mine[0]["path"]) == notmuch_db.lieer_maildir / "cur" / "19a0000000000007:2,"


def test_lieer_file_is_picked_whatever_the_order(notmuch_db: NotmuchCorpus) -> None:
    # A second copy inside lieer's Maildir: the pick is the first by name, every time.
    msg = CORPUS["two_files"]
    extra = notmuch_db.lieer_maildir / "cur" / "00000000000000aa:2,"
    extra.write_bytes((notmuch_db.lieer_maildir / "cur" / "19a0000000000007:2,").read_bytes())
    notmuch_db.run("new", "--quiet")
    for _ in range(3):
        (rec,) = [r for r in search("*", None, LIEER) if r["id"] == msg.message_id]
        assert Path(rec["path"]) == extra


def test_filename_without_gmail_id_is_identified_by_message_id(notmuch_db: NotmuchCorpus) -> None:
    # Decision 2026-12-17: no Gmail id from the filename, so a lieer file name
    # that does not parse is not an error for search.
    (rec,) = [
        r for r in search("*", None, LIEER) if r["id"] == CORPUS["bad_filename"].message_id
    ]
    assert Path(rec["path"]).name == "not-a-lieer-name.eml"
    assert rec["subject"] == CORPUS["bad_filename"].subject


def test_record_has_todays_shape(notmuch_db: NotmuchCorpus) -> None:
    (rec,) = search(f"id:{CORPUS['tab_routed'].message_id}", None, LIEER)
    msg = CORPUS["tab_routed"]
    assert rec["id"] == msg.message_id
    assert rec["subject"] == msg.subject
    assert rec["from"] == msg.sender
    assert rec["to"] == "Test User <me@example.test>"
    assert rec["date"] == "Fri, 06 Nov 2026 09:00:00 +0000"
    assert rec["body"].strip() == msg.body.strip()
    assert rec["headers"] == {
        "list-unsubscribe": "<https://example.invalid/unsub>",
        "list-unsubscribe-post": "List-Unsubscribe=One-Click",
        "precedence": "bulk",
        "feedback-id": "campaign42:shop-deals:example",
    }
    assert rec["has_unsubscribe"] is True
    assert rec["tags"] == ["inbox", "unread"]


def test_record_tags_are_the_messages_notmuch_tags(notmuch_db: NotmuchCorpus) -> None:
    (rec,) = search(f"id:{CORPUS['already_categorized'].message_id}", None, LIEER)
    assert rec["tags"] == sorted(notmuch_db.tags("already_categorized"))
    assert "newsletter" in rec["tags"]


def test_has_unsubscribe_false_for_personal_mail(notmuch_db: NotmuchCorpus) -> None:
    (rec,) = search(f"id:{CORPUS['personal'].message_id}", None, LIEER)
    assert rec["has_unsubscribe"] is False
    assert rec["headers"] == {}


def test_order_is_newest_first_and_limit_counts_messages(notmuch_db: NotmuchCorpus) -> None:
    everything = search("*", None, LIEER)
    dates = [CORPUS_BY_ID[r["id"]].date for r in everything]
    assert dates == sorted(dates, reverse=True)
    two = search("*", 2, LIEER)
    assert _ids(two) == _ids(everything)[:2]
    assert search("*", None, LIEER) == everything


CORPUS_BY_ID = {m.message_id: m for m in CORPUS.values()}


def test_search_writes_no_tag(notmuch_db: NotmuchCorpus) -> None:
    before = notmuch_db.run("dump")
    search(DEFAULT_QUERY, None, LIEER)
    search("*", 3, LIEER)
    assert notmuch_db.run("dump") == before


def test_file_that_cannot_be_read_fails_naming_the_file(notmuch_db: NotmuchCorpus) -> None:
    gone = notmuch_db.lieer_maildir / "cur" / "19a0000000000002:2,"
    gone.unlink()  # still in the index; lieer moved or removed it
    with pytest.raises(NotmuchError, match=str(gone)):
        search("*", None, LIEER)


def test_bad_lieer_maildir_is_refused(notmuch_db: NotmuchCorpus) -> None:
    for bad in ("", "/abs/mail", "../mail", 'a"b'):
        with pytest.raises(ValueError):
            search("*", None, bad)


def test_bad_limit_or_empty_query_is_refused(notmuch_db: NotmuchCorpus) -> None:
    with pytest.raises(ValueError):
        search("*", 0, LIEER)
    with pytest.raises(ValueError):
        search("  ", None, LIEER)


def test_notmuch_runs_do_not_grow_with_the_messages(
    notmuch_db: NotmuchCorpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Speed: one notmuch run starts and opens the database each time, so
    search may not run it once (or twice) per message, as it did before
    gmail-llm-labeler-531. Here: the config read, the id search, one show
    for every message's files and tags."""
    import email_labeler.notmuch_mail as nm

    runs: List[tuple[str, ...]] = []
    real = nm._notmuch

    def counting(*args: str, input: str | None = None) -> str:
        runs.append(args)
        return real(*args, input=input)

    monkeypatch.setattr(nm, "_notmuch", counting)
    records = search("*", None, LIEER)
    assert len(records) > 3
    assert len(runs) <= 3, runs


def test_tags_and_file_come_with_excluded_tags(notmuch_db: NotmuchCorpus) -> None:
    # A message whose tag is in search.exclude_tags, asked for by its tag:
    # its tags and its file still come back.
    msg = CORPUS["personal"]
    notmuch_db.run("tag", "+spam", "--", f"id:{msg.message_id}")
    (rec,) = search("tag:spam", None, LIEER)
    assert rec["id"] == msg.message_id
    assert "spam" in rec["tags"]
    assert Path(rec["path"]).is_relative_to(notmuch_db.lieer_maildir)


def test_relative_database_path_is_read_from_home(
    notmuch_db: NotmuchCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """notmuch reads a relative database.path from $HOME; so does search."""
    config = notmuch_db.config_path.read_text()
    relative = notmuch_db.root.relative_to(tmp_path)
    notmuch_db.config_path.write_text(config.replace(f"path={notmuch_db.root}\n", f"path={relative}\n"))
    set_local_env(monkeypatch, "HOME", str(tmp_path))
    records = search("*", None, LIEER)
    assert records
    for r in records:
        assert Path(r["path"]).is_relative_to(notmuch_db.lieer_maildir)


# ------------------------------------------------ faked: missing, failing


def test_notmuch_missing_is_a_clear_error(
    notmuch_db: NotmuchCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    set_local_env(monkeypatch, "PATH", str(empty))
    with pytest.raises(NotmuchError, match="notmuch not found"):
        search("*", None, LIEER)


def test_notmuch_nonzero_exit_is_a_clear_error(
    notmuch_db: NotmuchCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()
    fake = bin_dir / "notmuch"
    fake.write_text("#!/bin/sh\necho 'database is locked' >&2\nexit 3\n")
    fake.chmod(0o755)
    set_local_env(monkeypatch, "PATH", str(bin_dir))
    with pytest.raises(NotmuchError, match=r"exit 3.*database is locked"):
        search("*", None, LIEER)
