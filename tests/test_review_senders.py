"""review-senders on notmuch (bead gmail-llm-labeler-9fs.5, slice 4).

The CLI main() runs on a throwaway notmuch database (tests/helpers/corpus.py)
built from each test's own messages, or from the shared CORPUS for the golden
output. Nothing here reads the real mail or the old SQLite file.

To regenerate the golden output after a deliberate change:
    UPDATE_GOLDEN=1 venv/bin/python -m pytest --no-cov tests/test_review_senders.py
"""

import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pytest
import yaml

from email_labeler.gmail_utils import extract_domain
from email_labeler.pipeline import cli
from tests.helpers.corpus import (
    LIEER_ACCOUNT,
    CorpusMessage,
    NotmuchCorpus,
    build_notmuch_corpus,
    notmuch_binary,
)

GOLDEN_OUTPUT = Path(__file__).parent / "golden" / "review_senders.yaml"
CATEGORIES = ["transaction", "newsletter", "marketing", "cold-outreach", "main"]

Entry = Dict[str, Any]
MP = pytest.MonkeyPatch
Cap = pytest.CaptureFixture[str]


class TestExtractDomain:
    def test_plain_address(self) -> None:
        assert extract_domain("alice@example.com") == "example.com"

    def test_display_name_angle_brackets(self) -> None:
        assert extract_domain("Alice Smith <alice@example.com>") == "example.com"

    def test_uppercase_normalized(self) -> None:
        assert extract_domain("News@Mail.Substack.COM") == "substack.com"

    def test_subdomain_stripped_to_registered_domain(self) -> None:
        assert extract_domain("news@mail.substack.com") == "substack.com"

    def test_no_at_sign(self) -> None:
        assert extract_domain("nodomain") == ""

    def test_empty_string(self) -> None:
        assert extract_domain("") == ""

    def test_trailing_bracket_without_space(self) -> None:
        # Malformed address (trailing > without <) is not valid RFC 2822; parseaddr returns ""
        assert extract_domain("no-reply@updates.example.com>") == ""


# --------------------------------------------------------------- helpers


def run_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> Tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", ["gmail-pipeline", *args])
    code = cli.main()
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def mail(
    subject: str,
    sender: str,
    headers: Mapping[str, str] = {},
    *,
    days_ago: float = 1,
    tags: Sequence[str] = (),
    where: str = "lieer",
    body: str = "Hello.\n",
) -> Dict[str, Any]:
    """One message for review_db: new mail gets tag:inbox (inside the default query)."""
    return {
        "subject": subject, "sender": sender, "headers": dict(headers),
        "days_ago": days_ago, "tags": tuple(tags), "where": where, "body": body,
    }


ReviewDb = Callable[..., Path]


@pytest.fixture
def review_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ReviewDb:
    """build(messages, sender_rules=..., personal_domains=...) -> a config file.

    Builds a throwaway notmuch database of the messages (NOTMUCH_CONFIG points
    at it) and writes a 'label' config with the given rules next to it.
    """
    binary = notmuch_binary()
    if binary is None:
        pytest.skip("notmuch binary not found")

    def build(
        messages: List[Dict[str, Any]],
        sender_rules: Optional[Dict[str, str]] = None,
        personal_domains: Sequence[str] = (),
    ) -> Path:
        now = datetime.now(timezone.utc).replace(microsecond=0)
        corpus = {
            f"m{i}": CorpusMessage(
                role="review-senders test message",
                message_id=f"m{i}@review.test",
                gmail_id=f"19b{i:013d}",
                sender=m["sender"],
                subject=m["subject"],
                body=m["body"],
                date=now - timedelta(days=m["days_ago"]),
                llm_category=None,
                extra_headers=tuple(m["headers"].items()),
                files=((m["where"], f"19b{i:013d}:2,"),),
                tags=m["tags"],
            )
            for i, m in enumerate(messages)
        }
        db = build_notmuch_corpus(tmp_path, binary, corpus)
        _point_notmuch_at(db, tmp_path, monkeypatch)
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump({"pipeline": {
            "extract": {"lieer_maildir": f"{LIEER_ACCOUNT}/mail"},
            "transform": {
                "model": "qwen2.5:7b",
                "categories": CATEGORIES,
                "sender_rules": sender_rules or {},
                "personal_domains": list(personal_domains),
            },
        }}))
        return config

    return build


def _point_notmuch_at(db: NotmuchCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTMUCH_CONFIG", str(db.config_path))
    monkeypatch.delenv("NOTMUCH_DATABASE", raising=False)
    monkeypatch.delenv("NOTMUCH_PROFILE", raising=False)
    configured = Path(db.run("config", "get", "database.path").strip()).resolve()
    assert configured.is_relative_to(tmp_path.resolve()), configured


def review(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    *extra: str,
) -> List[Entry]:
    code, out, err = run_cli(monkeypatch, capsys, "review-senders", "--config", str(config), *extra)
    assert code == 0, err
    result = yaml.safe_load(out)
    return result or []


def entry(output: List[Entry], rule: str) -> Entry:
    return next(e for e in output if e["rule"] == rule)


pytestmark = pytest.mark.notmuch


# ------------------------------------------- ported from the SQLite version


class TestReviewSenders:
    def test_groups_by_domain(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db([
            mail("Deal alert", "deals@amazon.com"),
            mail("Order shipped", "shipping@amazon.com"),  # same domain
            mail("Weekly digest", "news@mail.substack.com", {"List-Unsubscribe": "<url>"}),
        ])
        output = review(monkeypatch, capsys, config)
        rules = {e["rule"] for e in output}
        assert "amazon.com" in rules
        assert "substack.com" in rules  # subdomain stripped to registered domain
        assert entry(output, "amazon.com")["count"] == 2

    def test_excludes_configured_domains(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db(
            [
                mail("Weekly", "news@substack.com", {"List-Unsubscribe": "<url>"}),
                mail("Order", "ship@amazon.com"),
            ],
            sender_rules={"substack.com": "newsletter"},
        )
        rules = {e["rule"] for e in review(monkeypatch, capsys, config)}
        assert "substack.com" not in rules
        assert "amazon.com" in rules

    def test_excludes_configured_address_but_keeps_domain_siblings(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        """A full-address rule drops only that sender; other senders on the same domain stay."""
        config = review_db(
            [
                mail("Job opportunity", "recruiter@gmail.com"),
                mail("Re: dinner", "friend@gmail.com"),
            ],
            sender_rules={"recruiter@gmail.com": "marketing"},
        )
        gmail_entry = entry(review(monkeypatch, capsys, config), "gmail.com")
        assert gmail_entry["count"] == 1
        assert {s["subject"] for s in gmail_entry["samples"]} == {"Re: dinner"}

    def test_personal_domain_broken_out_per_sender(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        """Personal domains surface as individual address-keyed rows (with the full subject
        list); non-personal domains still collapse into one domain row."""
        config = review_db(
            [
                mail("Senior Eng role at X", "recruiter@gmail.com"),
                mail("Following up on the role", "recruiter@gmail.com"),
                mail("Re: dinner", "friend@gmail.com"),
                mail("Deal alert", "deals@amazon.com"),
                mail("Order shipped", "shipping@amazon.com"),
            ],
            personal_domains=["gmail.com"],
        )
        output = review(monkeypatch, capsys, config)
        rules = {e["rule"] for e in output}
        assert "gmail.com" not in rules
        assert {"recruiter@gmail.com", "friend@gmail.com"} <= rules
        assert "amazon.com" in rules

        recruiter = entry(output, "recruiter@gmail.com")
        assert recruiter["count"] == 2
        assert {s["subject"] for s in recruiter["samples"]} == {
            "Senior Eng role at X", "Following up on the role",
        }
        assert entry(output, "amazon.com")["count"] == 2

    def test_sorted_by_count_descending(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db(
            [mail("Sub", "a@rare.com")] + [mail(f"Sub {i}", "b@common.com") for i in range(3)]
        )
        output = review(monkeypatch, capsys, config)
        assert [e["rule"] for e in output] == ["common.com", "rare.com"]
        assert [e["count"] for e in output] == [3, 1]

    def test_samples_include_all_items(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db([mail(f"Subject {i}", "news@big.com") for i in range(10)])
        big = entry(review(monkeypatch, capsys, config), "big.com")
        assert big["count"] == 10
        assert len(big["samples"]) == 10

    def test_headers_included_in_samples(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db([
            mail("Weekly", "news@letters.com", {
                "List-Unsubscribe": "<https://unsub.example.com>", "Precedence": "bulk",
            }),
        ])
        sample = review(monkeypatch, capsys, config)[0]["samples"][0]
        assert sample["headers"] == {
            "list-unsubscribe": "<https://unsub.example.com>", "precedence": "bulk",
        }
        assert "has_unsubscribe" in sample

    def test_has_unsubscribe_true_when_header_present(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db([mail("Weekly", "news@letters.com", {"List-Unsubscribe": "<url>"})])
        assert review(monkeypatch, capsys, config)[0]["samples"][0]["has_unsubscribe"] is True

    def test_has_unsubscribe_false_without_header_or_body_link(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db([mail("Hi", "pal@letters.com")])
        assert review(monkeypatch, capsys, config)[0]["samples"][0]["has_unsubscribe"] is False


# ------------------------------------------------------ new on notmuch


class TestWhichMail:
    def test_default_window_is_four_weeks(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db([
            mail("Recent", "new@recent.example", days_ago=20),
            mail("Old", "old@stale.example", days_ago=40),
        ])
        assert {e["rule"] for e in review(monkeypatch, capsys, config)} == {"recent.example"}

    def test_since_widens_the_window(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db([
            mail("Recent", "new@recent.example", days_ago=20),
            mail("Old", "old@stale.example", days_ago=40),
        ])
        rules = {e["rule"] for e in review(monkeypatch, capsys, config, "--since", "60d")}
        assert rules == {"recent.example", "stale.example"}

    def test_only_the_labelers_mail(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        """Mail the query selects or a category tag marks; not sent mail, not mail
        archived by hand, not mail outside lieer's Maildir."""
        config = review_db([
            mail("In the inbox", "a@inbox.example"),
            mail("Labeled then archived", "b@labeled.example", tags=["-inbox", "marketing"]),
            mail("I sent this", "me@sent.example", tags=["-inbox", "sent"]),
            mail("Archived by hand", "c@archived.example", tags=["-inbox"]),
            mail("Other Maildir", "d@linkedin.example", where="other"),
        ])
        rules = {e["rule"] for e in review(monkeypatch, capsys, config)}
        assert rules == {"inbox.example", "labeled.example"}

    def test_empty_window_prints_an_empty_list(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db([mail("Old", "old@stale.example", days_ago=40)])
        code, out, _ = run_cli(monkeypatch, capsys, "review-senders", "--config", str(config))
        assert code == 0
        assert yaml.safe_load(out) == []

    @pytest.mark.parametrize("since", ["2 weeks", 'x"y', "1d) or (tag:x", ""])
    def test_since_must_be_one_date_term(
        self, since: str, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db([mail("Hi", "a@inbox.example")])
        code, out, err = run_cli(
            monkeypatch, capsys, "review-senders", "--config", str(config), "--since", since
        )
        assert code == 2
        assert out == ""
        assert "--since" in err

    def test_since_notmuch_cannot_read_exits_2(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db([mail("Hi", "a@inbox.example")])
        code, out, err = run_cli(
            monkeypatch, capsys, "review-senders", "--config", str(config), "--since", "bogus"
        )
        assert code == 2
        assert out == ""
        assert "review-senders: error:" in err


class TestNothingKept:
    def test_samples_are_not_logged_or_written(
        self,
        review_db: ReviewDb,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        config = review_db([
            mail("Secret subject 42", "someone@private.example", {"List-Id": "<private-list>"}),
        ])
        monkeypatch.chdir(tmp_path)
        before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if ".notmuch" not in p.parts}

        with caplog.at_level(logging.DEBUG):
            output = review(monkeypatch, capsys, config)

        assert entry(output, "private.example")["samples"][0]["subject"] == "Secret subject 42"
        logged = "\n".join(r.getMessage() for r in caplog.records)
        for secret in ("Secret subject 42", "someone@private.example", "private-list"):
            assert secret not in logged
        after = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if ".notmuch" not in p.parts}
        assert after == before  # no file made or changed (the LLM logs included)


# ------------------------------------------------------------- golden


def test_review_senders_golden_output(
    notmuch_db: NotmuchCorpus,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The shared corpus, end to end: substack.com is ruled, gmail.com is a personal
    domain (one row per address), the LinkedIn Maildir is outside lieer's path."""
    code, out, err = run_cli(
        monkeypatch, capsys, "review-senders", "--config", str(config_file),
        "--since", "2026-11-01",
    )
    assert code == 0, err

    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN_OUTPUT.write_text(out)
    assert GOLDEN_OUTPUT.exists(), f"run with UPDATE_GOLDEN=1 to write {GOLDEN_OUTPUT}"
    assert out == GOLDEN_OUTPUT.read_text()

    output = yaml.safe_load(out)
    counts = [e["count"] for e in output]
    assert counts == sorted(counts, reverse=True)
    rules = {e["rule"] for e in output}
    assert "substack.com" not in rules and "linkedin.com" not in rules
    assert "alice.friend@gmail.com" in rules
