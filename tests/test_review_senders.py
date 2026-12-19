"""review-senders on notmuch (bead gmail-llm-labeler-9fs.5, slice 4).

The CLI main() runs on a throwaway notmuch database (tests/helpers/corpus.py)
built from each test's own messages, or from the shared CORPUS for the golden
output. Nothing here reads the real mail.

To regenerate the golden output after a deliberate change:
    UPDATE_GOLDEN=1 venv/bin/python -m pytest tests/test_review_senders.py
"""

import logging
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import pytest
import yaml
from misty_config import ConfigError

from email_labeler import cli
from email_labeler.label_config import load_label_file
from tests.helpers.corpus import (
    LIEER_ACCOUNT,
    CorpusMessage,
    NotmuchCorpus,
    build_notmuch_corpus,
    notmuch_binary,
    point_notmuch_at,
)

GOLDEN_OUTPUT = Path(__file__).parent / "golden" / "review_senders.yaml"
GOLDEN_COMPACT = Path(__file__).parent / "golden" / "review_senders.txt"
CATEGORIES = ["transaction", "newsletter", "marketing", "cold-outreach", "main"]

Entry = Dict[str, Any]
MP = pytest.MonkeyPatch
Cap = pytest.CaptureFixture[str]


# --------------------------------------------------------------- helpers


def run_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> Tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", ["gmail-llm", *args])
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
    """build(messages, sender_rules=..., personal_domains=..., review=...) -> a config file.

    Builds a throwaway notmuch database of the messages (NOTMUCH_CONFIG points
    at it) and writes a 'label' config with the given rules next to it.
    """
    binary = notmuch_binary()
    if binary is None:
        pytest.skip("notmuch binary not found")

    def build(
        messages: List[Dict[str, Any]],
        sender_rules: Dict[str, str] | None = None,
        personal_domains: Sequence[str] = (),
        review: Dict[str, Any] | None = None,
    ) -> Path:
        now = datetime.now(UTC).replace(microsecond=0)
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
        point_notmuch_at(db, tmp_path, monkeypatch)
        config = tmp_path / "config.yaml"
        data: Dict[str, Any] = {"pipeline": {
            "extract": {"lieer_maildir": f"{LIEER_ACCOUNT}/mail"},
            "transform": {
                "model": "qwen2.5:7b",
                "categories": CATEGORIES,
                "sender_rules": sender_rules or {},
                "personal_domains": list(personal_domains),
            },
        }}
        if review is not None:
            data["review"] = review
        config.write_text(yaml.safe_dump(data))
        return config

    return build


def review(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    *extra: str,
) -> List[Entry]:
    """The --verbose output (the full YAML list), parsed."""
    code, out, err = run_cli(
        monkeypatch, capsys, "review-senders", "--config", str(config), "--verbose", *extra
    )
    assert code == 0, err
    result = yaml.safe_load(out)
    return result or []


def entry(output: List[Entry], rule: str) -> Entry:
    return next(e for e in output if e["rule"] == rule)


pytestmark = pytest.mark.notmuch


# ------------------------------------------- grouping, exclusion, signals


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


# ------------------------------------------------------- which mail it reads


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
        code, out, _ = run_cli(
            monkeypatch, capsys, "review-senders", "--config", str(config), "--verbose"
        )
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
        "--since", "2026-11-01", "--verbose",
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


# ---------------------------------------------- suggested category (9v3.1)


class TestSuggestion:
    """Each entry gets suggested / agreement / split from the category tags
    'label' already gave the sender's mail."""

    def test_majority_category_is_suggested(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            [mail(f"Receipt {i}", "billing@shop.example", tags=["transaction"]) for i in range(3)]
            + [mail("Sale", "deals@shop.example", tags=["marketing"])]
        )
        shop = entry(review(monkeypatch, capsys, config), "shop.example")
        assert shop["suggested"] == "transaction"
        assert shop["agreement"] == "3/4"
        assert shop["split"] == {"transaction": 3, "marketing": 1}

    def test_untagged_mail_does_not_count(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db([
            mail("Weekly", "news@letters.example", tags=["newsletter"]),
            mail("Weekly again", "news@letters.example", tags=["newsletter"]),
            mail("Not labeled yet", "news@letters.example"),
            mail("Archived, starred", "news@letters.example", tags=["flagged", "promotions"]),
        ])
        letters = entry(review(monkeypatch, capsys, config), "letters.example")
        assert letters["count"] == 4
        assert letters["suggested"] == "newsletter"
        assert letters["agreement"] == "2/2"
        assert letters["split"] == {"newsletter": 2}

    def test_no_tagged_mail_suggests_nothing(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db([mail("Hi", "pal@fresh.example")])
        fresh = entry(review(monkeypatch, capsys, config), "fresh.example")
        assert fresh["suggested"] is None
        assert fresh["agreement"] is None
        assert fresh["split"] == {}

    def test_a_tie_suggests_nothing(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        """Split ties are listed in the order of the categories (config order)."""
        config = review_db([
            mail("Sale", "a@mixed.example", tags=["marketing"]),
            mail("Order", "b@mixed.example", tags=["transaction"]),
        ])
        mixed = entry(review(monkeypatch, capsys, config), "mixed.example")
        assert mixed["suggested"] is None
        assert mixed["agreement"] == "1/2"
        assert list(mixed["split"].items()) == [("transaction", 1), ("marketing", 1)]

    def test_split_is_largest_first(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db(
            [mail("Hi", "x@big.example", tags=["main"])]
            + [mail(f"Promo {i}", "x@big.example", tags=["marketing"]) for i in range(2)]
            + [mail(f"News {i}", "x@big.example", tags=["newsletter"]) for i in range(3)]
        )
        big = entry(review(monkeypatch, capsys, config), "big.example")
        assert list(big["split"]) == ["newsletter", "marketing", "main"]
        assert big["suggested"] == "newsletter"
        assert big["agreement"] == "3/6"

    def test_message_with_two_category_tags_counts_once_in_the_total(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db([
            mail("Both", "x@two.example", tags=["newsletter", "marketing"]),
            mail("News", "x@two.example", tags=["newsletter"]),
        ])
        two = entry(review(monkeypatch, capsys, config), "two.example")
        assert two["suggested"] == "newsletter"
        assert two["agreement"] == "2/2"
        assert two["split"] == {"newsletter": 2, "marketing": 1}

    def test_new_keys_come_after_count(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db([mail("Hi", "pal@fresh.example", tags=["main"])])
        (e,) = review(monkeypatch, capsys, config)
        assert list(e) == ["rule", "count", "suggested", "agreement", "split", "samples"]


# ------------------------------------------------ compact output (9v3.2)


def compact(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Path,
    *extra: str,
) -> str:
    """The default output, as printed."""
    code, out, err = run_cli(monkeypatch, capsys, "review-senders", "--config", str(config), *extra)
    assert code == 0, err
    return out


def pasted(out: str) -> Dict[str, str]:
    """The rules the output gives when pasted under 'sender_rules:'."""
    return yaml.safe_load("sender_rules:\n" + out)["sender_rules"] or {}


def receipts(n: int, tag: str = "transaction") -> List[Dict[str, Any]]:
    """n receipts from shop.example, Receipt 0 the newest."""
    return [
        mail(f"Receipt {i}", "billing@shop.example", days_ago=1 + i / 10, tags=[tag])
        for i in range(n)
    ]


# The default agreement, and no minimum count: small test senders can be rules.
LOW = {"write_min_agreement": 0.8, "write_min_messages": 1}


class TestCompact:
    def test_sure_senders_paste_under_sender_rules(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            receipts(2)
            + [mail("Weekly", "news@letters.example", tags=["newsletter"])]
            + [mail("Hi", "pal@fresh.example")],
            review=LOW,
        )
        out = compact(monkeypatch, capsys, config)
        assert pasted(out) == {"shop.example": "transaction", "letters.example": "newsletter"}

    def test_the_whole_output(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db(
            [mail("Ruled", "x@ruled.example", tags=["marketing"])]
            + [mail("Weekly", "news@letters.example", tags=["newsletter"])]
            + receipts(3)
            + [mail("Hi", "pal@fresh.example")],
            sender_rules={"ruled.example": "marketing"},
            review=LOW,
        )
        assert compact(monkeypatch, capsys, config) == (
            "# 3 senders, 5 messages without a rule. Rules cover 1 of 6 messages (17%).\n"
            + ADDITIONS
            + "# transaction\n"
            '  shop.example: transaction  # 3/3 · "Receipt 0", "Receipt 1", "Receipt 2"\n'
            "# newsletter\n"
            '  letters.example: newsletter  # 1/1 · "Weekly"\n'
            "# ---- unsure: no category tag, under 80% agreement, or under 1 message ----\n"
            '#  fresh.example:  # no category tag · "Hi"\n'
            "# --write would add these 2 rules (at least 1 message and 80% agreement): "
            "run the same command with --write (gmail-llm review-senders --write, "
            "or task review-senders -- --write). It keeps a .bak and prints the diff.\n"
        )

    def test_groups_follow_the_categories_then_the_count(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            [mail("Hi", "x@one.example", tags=["main"])]
            + [mail(f"Hi {i}", "x@two.example", tags=["main"]) for i in range(2)]
            + [mail("News", "x@news.example", tags=["newsletter"])],
            review=LOW,
        )
        keys = [line.split(":")[0].strip() for line in
                compact(monkeypatch, capsys, config).splitlines()[2:-1]]
        assert keys == ["# newsletter", "news.example", "# main", "two.example", "one.example"]

    def test_at_the_threshold_is_sure_below_is_unsure(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        """4/5 is 80%: a rule. 3/4 is 75%: commented out, with the rest of the split."""
        config = review_db(
            receipts(4) + [mail("Sale", "deals@shop.example", tags=["marketing"])]
            + [mail(f"News {i}", "x@mixed.example", days_ago=2 + i, tags=["newsletter"])
               for i in range(3)]
            + [mail("Promo", "x@mixed.example", tags=["marketing"])],
            review=LOW,
        )
        out = compact(monkeypatch, capsys, config)
        assert pasted(out) == {"shop.example": "transaction"}
        assert "  shop.example: transaction  # 4/5 (marketing 1) · " in out
        assert '#  mixed.example: newsletter  # 3/4 (marketing 1) · "Promo", "News 0", "News 1"\n' in out

    def test_a_tie_is_unsure(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db([
            mail("Sale", "a@mixed.example", tags=["marketing"]),
            mail("Order", "b@mixed.example", days_ago=2, tags=["transaction"]),
        ])
        out = compact(monkeypatch, capsys, config)
        assert pasted(out) == {}
        assert '#  mixed.example:  # tie 1/2 (transaction 1, marketing 1) · "Sale", "Order"\n' in out

    def test_untagged_mail_shows_the_count(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            receipts(2) + [mail("Not labeled yet", "billing@shop.example")], review=LOW
        )
        out = compact(monkeypatch, capsys, config)
        assert "  shop.example: transaction  # 2/2 of 3 · " in out

    def test_subjects_are_few_distinct_and_short(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        long = "A subject line that goes on and on, well past fifty characters"
        config = review_db(
            [mail("Same", "x@many.example", days_ago=1 + i / 10, tags=["main"]) for i in range(3)]
            + [mail(long, "x@many.example", days_ago=2, tags=["main"])]
            + [mail('Say "hi"', "x@many.example", days_ago=3, tags=["main"])]
            + [mail("Fourth", "x@many.example", days_ago=4, tags=["main"])],
            review=LOW,
        )
        out = compact(monkeypatch, capsys, config)
        line = next(x for x in out.splitlines() if x.startswith("  many.example:"))
        assert line == (
            '  many.example: main  # 6/6 · "Same", '
            '"A subject line that goes on and on, well past fift…", "Say \\"hi\\""'
        )

    def test_min_count_hides_small_senders(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            receipts(3)
            + [mail("Hi", "pal@fresh.example"), mail("Hi", "x@other.example", tags=["main"])],
            review=LOW,
        )
        out = compact(monkeypatch, capsys, config, "--min-count", "2")
        assert out.splitlines()[0] == (
            "# 1 sender, 3 messages without a rule (2 senders hidden by --min-count). "
            "Rules cover 0 of 5 messages (0%)."
        )
        assert "fresh.example" not in out and "other.example" not in out
        assert pasted(out) == {"shop.example": "transaction"}

    def test_min_count_applies_to_verbose(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(receipts(2) + [mail("Hi", "pal@fresh.example")])
        output = review(monkeypatch, capsys, config, "--min-count", "2")
        assert [e["rule"] for e in output] == ["shop.example"]

    def test_min_count_must_be_positive(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db([mail("Hi", "pal@fresh.example")])
        code, out, _ = run_cli(
            monkeypatch, capsys, "review-senders", "--config", str(config), "--min-count", "0"
        )
        assert code == 2
        assert out == "" or "fresh.example" not in out

    def test_empty_window(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db([mail("Old", "old@stale.example", days_ago=40)])
        assert compact(monkeypatch, capsys, config) == (
            "# 0 senders, 0 messages without a rule. Rules cover 0 of 0 messages.\n"
        )

    def test_subjects_are_not_logged(
        self,
        review_db: ReviewDb,
        monkeypatch: MP,
        capsys: Cap,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        config = review_db([mail("Secret subject 42", "someone@private.example")])
        with caplog.at_level(logging.DEBUG):
            out = compact(monkeypatch, capsys, config)
        assert "Secret subject 42" in out
        assert "Secret subject 42" not in "\n".join(r.getMessage() for r in caplog.records)


CONFLICTS = "# ---- rules whose recent mail disagrees (report only: no rule is changed) ----\n"


class TestConflicts:
    def test_a_rule_whose_mail_has_another_category_is_reported(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            [mail(f"Sale {i}", "deals@acme.example", days_ago=1 + i, tags=["marketing"])
             for i in range(4)]
            + [mail("Order", "orders@acme.example", tags=["transaction"])],
            sender_rules={"acme.example": "transaction"},
        )
        out = compact(monkeypatch, capsys, config)
        assert out.endswith(CONFLICTS + "# acme.example: transaction  # recent: marketing 4/5\n")
        assert pasted(out) == {}

    def test_at_the_threshold_is_quiet_below_is_reported(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        """4/5 on the rule's category is 80%: quiet. 3/4 is 75%: reported."""
        config = review_db(
            receipts(4) + [mail("Sale", "deals@shop.example", tags=["marketing"])]
            + [mail(f"News {i}", "x@mixed.example", days_ago=2 + i, tags=["newsletter"])
               for i in range(3)]
            + [mail("Promo", "x@mixed.example", tags=["marketing"])],
            sender_rules={"shop.example": "transaction", "mixed.example": "newsletter"},
        )
        out = compact(monkeypatch, capsys, config)
        assert out.endswith(CONFLICTS + "# mixed.example: newsletter  # recent: marketing 1/4\n")

    def test_the_threshold_is_write_min_agreement(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        """3/4 is 75%: reported under the default 80%, quiet under 70%."""
        mixed = (
            [mail(f"News {i}", "x@mixed.example", days_ago=2 + i, tags=["newsletter"])
             for i in range(3)]
            + [mail("Promo", "x@mixed.example", tags=["marketing"])]
        )
        rules = {"mixed.example": "newsletter"}
        assert CONFLICTS in compact(monkeypatch, capsys, review_db(mixed, sender_rules=rules))
        config = review_db(
            mixed, sender_rules=rules,
            review={"write_min_agreement": 0.7, "write_min_messages": 10},
        )
        assert CONFLICTS not in compact(monkeypatch, capsys, config)

    def test_others_largest_first(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            [mail("News", "x@acme.example", tags=["newsletter"])]
            + [mail(f"Sale {i}", "x@acme.example", days_ago=2 + i, tags=["marketing"])
               for i in range(2)],
            sender_rules={"acme.example": "transaction"},
        )
        out = compact(monkeypatch, capsys, config)
        assert out.endswith(
            "# acme.example: transaction  # recent: marketing 2/3, newsletter 1/3\n"
        )

    def test_largest_rule_first(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        config = review_db(
            [mail("Sale", "x@small.example", tags=["marketing"])]
            + [mail(f"Sale {i}", "x@big.example", days_ago=2 + i, tags=["marketing"])
               for i in range(2)],
            sender_rules={"small.example": "transaction", "big.example": "transaction"},
        )
        out = compact(monkeypatch, capsys, config)
        assert out.endswith(
            CONFLICTS
            + "# big.example: transaction  # recent: marketing 2/2\n"
            + "# small.example: transaction  # recent: marketing 1/1\n"
        )

    def test_the_address_rule_wins_over_the_domain_rule(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            [mail(f"Sale {i}", "deals@acme.example", days_ago=1 + i, tags=["marketing"])
             for i in range(3)]
            + [mail("Order", "orders@acme.example", tags=["transaction"])],
            sender_rules={"acme.example": "transaction", "deals@acme.example": "marketing"},
        )
        assert CONFLICTS not in compact(monkeypatch, capsys, config)

    def test_an_address_rule_is_reported_by_its_address(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            [mail("Hi", "pal@gmail.com", tags=["main"])],
            sender_rules={"pal@gmail.com": "cold-outreach"},
            personal_domains=["gmail.com"],
        )
        out = compact(monkeypatch, capsys, config)
        assert out.endswith(CONFLICTS + "# pal@gmail.com: cold-outreach  # recent: main 1/1\n")

    def test_untagged_and_old_mail_do_not_count(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            [mail("Not labeled yet", "x@acme.example"),
             mail("Old sale", "x@acme.example", days_ago=40, tags=["marketing"]),
             mail("Not labeled either", "x@quiet.example")],
            sender_rules={"acme.example": "transaction", "quiet.example": "marketing"},
        )
        assert CONFLICTS not in compact(monkeypatch, capsys, config)

    def test_verbose_still_parses_and_reports(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            [mail("Sale", "x@acme.example", tags=["marketing"]),
             mail("Hi", "pal@fresh.example")],
            sender_rules={"acme.example": "transaction"},
        )
        code, out, err = run_cli(
            monkeypatch, capsys, "review-senders", "--config", str(config), "--verbose"
        )
        assert code == 0, err
        assert out.endswith(CONFLICTS + "# acme.example: transaction  # recent: marketing 1/1\n")
        assert [e["rule"] for e in yaml.safe_load(out)] == ["fresh.example"]

    def test_the_config_is_not_changed(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(
            [mail("Sale", "x@acme.example", tags=["marketing"])],
            sender_rules={"acme.example": "transaction"},
        )
        before = config.read_text()
        assert CONFLICTS in compact(monkeypatch, capsys, config)
        assert config.read_text() == before


def test_review_senders_golden_compact(
    notmuch_db: NotmuchCorpus,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The default output on the shared corpus."""
    code, out, err = run_cli(
        monkeypatch, capsys, "review-senders", "--config", str(config_file),
        "--since", "2026-11-01",
    )
    assert code == 0, err
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN_COMPACT.write_text(out)
    assert GOLDEN_COMPACT.exists(), f"run with UPDATE_GOLDEN=1 to write {GOLDEN_COMPACT}"
    assert out == GOLDEN_COMPACT.read_text()
    assert pasted(out) == {}  # no sender reaches write_min_messages 10


# ------------------------------------------------------ --write (9v3.4)


RULES_TEXT = """\
# My rules. This comment stays.
sender_rules:
  # people
  friend@gmail.com: main
  old.example: newsletter   # kept as is

# Freemail: broken out per sender.
personal_domains:
  - gmail.com
"""
OLD_RULES = {"friend@gmail.com": "main", "old.example": "newsletter"}


def with_rules_file(
    config: Path, text: str = RULES_TEXT, review: Dict[str, Any] | None = None
) -> Path:
    """Turn a review_db config into one whose rules live in rules.yaml (text),
    next to it, with the given review: block. Returns the rules file."""
    data = yaml.safe_load(config.read_text())
    transform = data["pipeline"]["transform"]
    del transform["sender_rules"], transform["personal_domains"]
    transform["sender_rules_file"] = "rules.yaml"
    if review is not None:
        data["review"] = review
    config.write_text(yaml.safe_dump(data))
    rules = config.parent / "rules.yaml"
    rules.write_text(text)
    return rules


def write_run(
    monkeypatch: MP, capsys: Cap, config: Path, *extra: str
) -> Tuple[int, str, str]:
    return run_cli(monkeypatch, capsys, "review-senders", "--config", str(config), "--write", *extra)


def batch_header() -> str:
    return f"  # ---- {date.today().isoformat()} review-senders batch ----\n"


def sure_mail() -> List[Dict[str, Any]]:
    """shop.example: 10 transaction; letters.example: 9 newsletter + 1 marketing;
    tiny.example: 2 marketing (too few); mixed.example: 6 newsletter + 4 marketing
    (60%: too unsure); pal@gmail.com: 10 main (a personal-domain address)."""
    return (
        receipts(10)
        + [mail(f"News {i}", "news@letters.example", days_ago=2 + i / 10, tags=["newsletter"])
           for i in range(9)]
        + [mail("Promo", "news@letters.example", days_ago=3, tags=["marketing"])]
        + [mail(f"Sale {i}", "x@tiny.example", days_ago=2, tags=["marketing"]) for i in range(2)]
        + [mail(f"Mixed {i}", "x@mixed.example", days_ago=4 + i / 10,
                tags=["newsletter" if i < 6 else "marketing"]) for i in range(10)]
        + [mail(f"Hi {i}", "pal@gmail.com", days_ago=5 + i / 10, tags=["main"])
           for i in range(10)]
    )


class TestWrite:
    def test_appends_a_dated_batch_at_the_end_of_sender_rules(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        rules = with_rules_file(review_db(sure_mail(), personal_domains=["gmail.com"]))
        code, out, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 0, err
        batch = (
            batch_header()
            + "  # transaction\n"
            + "  shop.example: transaction  # 10/10\n"
            + "  # newsletter\n"
            + "  letters.example: newsletter  # 9/10\n"
            + "  # main\n"
            + "  pal@gmail.com: main  # 10/10\n"
        )
        cut = RULES_TEXT.index("\n\n# Freemail")
        assert rules.read_text() == RULES_TEXT[: cut + 1] + batch + RULES_TEXT[cut + 1:]

    def test_the_new_file_loads_with_the_old_rules_and_the_new(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        rules = with_rules_file(review_db(sure_mail(), personal_domains=["gmail.com"]))
        code, _, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 0, err
        loaded = load_label_file(str(rules.parent / "config.yaml")).pipeline.transform
        assert loaded.sender_rules == {
            **OLD_RULES, "shop.example": "transaction", "letters.example": "newsletter",
            "pal@gmail.com": "main",
        }
        assert loaded.personal_domains == ("gmail.com",)

    def test_writes_a_backup_and_prints_the_diff(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        rules = with_rules_file(review_db(receipts(10)))
        code, out, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 0, err
        assert (rules.parent / "rules.yaml.bak").read_text() == RULES_TEXT
        assert f"--- {rules}\n+++ {rules}\n" in out
        assert "\n+  shop.example: transaction  # 10/10\n" in out
        assert "\n-" not in out.split(f"+++ {rules}\n")[1]  # only additions
        # The report comes first, as without --write.
        assert out.startswith("# 1 sender, 10 messages without a rule.")

    def test_the_thresholds_come_from_the_review_block(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        rules = with_rules_file(
            review_db(sure_mail(), personal_domains=["gmail.com"]),
            review={"write_min_agreement": 0.6, "write_min_messages": 2},
        )
        code, _, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 0, err
        added = set(load_label_file(str(rules.parent / "config.yaml"))
                    .pipeline.transform.sender_rules) - set(OLD_RULES)
        assert added == {
            "shop.example", "letters.example", "tiny.example", "mixed.example", "pal@gmail.com",
        }

    def test_min_count_also_limits_what_is_written(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        """tiny.example (2 messages) passes the review block but not --min-count 3."""
        rules = with_rules_file(
            review_db(sure_mail(), personal_domains=["gmail.com"]),
            review={"write_min_agreement": 0.8, "write_min_messages": 2},
        )
        code, _, err = write_run(
            monkeypatch, capsys, rules.parent / "config.yaml", "--min-count", "3"
        )
        assert code == 0, err
        added = set(load_label_file(str(rules.parent / "config.yaml"))
                    .pipeline.transform.sender_rules) - set(OLD_RULES)
        assert added == {"shop.example", "letters.example", "pal@gmail.com"}

    def test_nothing_confident_writes_nothing(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        rules = with_rules_file(review_db(receipts(3)))
        code, out, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 0, err
        assert rules.read_text() == RULES_TEXT
        assert not (rules.parent / "rules.yaml.bak").exists()
        assert out.endswith(
            "review-senders --write: no sender has at least 10 messages and 80% agreement; "
            "nothing written\n"
        )

    def test_existing_rules_are_never_changed(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        """old.example's mail now says marketing: a conflict, reported, not written."""
        rules = with_rules_file(review_db(
            [mail(f"Sale {i}", "x@old.example", days_ago=1 + i / 10, tags=["marketing"])
             for i in range(10)]
        ))
        code, out, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 0, err
        assert CONFLICTS in out
        assert rules.read_text() == RULES_TEXT

    def test_follows_the_files_indent(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        text = "sender_rules:\n    old.example: newsletter\n"
        rules = with_rules_file(review_db(receipts(10)), text=text)
        code, _, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 0, err
        assert rules.read_text() == (
            text + batch_header().replace("  ", "    ", 1)
            + "    # transaction\n    shop.example: transaction  # 10/10\n"
        )

    @pytest.mark.parametrize("text", ["", "personal_domains:\n  - gmail.com\n",
                                      "personal_domains: [gmail.com]"])
    def test_no_sender_rules_key_starts_one_at_the_end(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap, text: str
    ) -> None:
        rules = with_rules_file(review_db(receipts(10)), text=text)
        code, _, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 0, err
        prefix = text if text.endswith("\n") or not text else text + "\n"
        assert rules.read_text() == (
            prefix + "sender_rules:\n" + batch_header()
            + "  # transaction\n  shop.example: transaction  # 10/10\n"
        )

    def test_an_empty_sender_rules_key_gets_the_batch_under_it(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        text = "sender_rules:\npersonal_domains:\n  - gmail.com\n"
        rules = with_rules_file(review_db(receipts(10)), text=text)
        code, _, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 0, err
        assert rules.read_text() == (
            "sender_rules:\n" + batch_header()
            + "  # transaction\n  shop.example: transaction  # 10/10\n"
            + "personal_domains:\n  - gmail.com\n"
        )

    def test_a_flow_mapping_is_refused(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        text = "sender_rules: {old.example: newsletter}\n"
        rules = with_rules_file(review_db(receipts(10)), text=text)
        code, _, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 2
        assert "not a block mapping" in err
        assert rules.read_text() == text
        assert not (rules.parent / "rules.yaml.bak").exists()

    def test_a_new_text_that_does_not_load_is_refused(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        """Whatever load_label_file refuses in the new text, the file stays."""
        from email_labeler import review_senders

        def refuse(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("sender_rules_text") is not None:
                raise ConfigError("Invalid sender_rules_file: refused for the test")
            return load_label_file(*args, **kwargs)

        rules = with_rules_file(review_db(receipts(10)))
        monkeypatch.setattr(review_senders, "load_label_file", refuse)
        code, _, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 2
        assert "refused for the test" in err
        assert rules.read_text() == RULES_TEXT
        assert not (rules.parent / "rules.yaml.bak").exists()

    def test_a_new_text_that_reads_back_wrong_is_refused(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        """Two sender_rules: keys: YAML keeps the last, the batch goes in the
        first, so the new rules do not read back."""
        text = "sender_rules:\n  a.example: main\nsender_rules:\n  old.example: newsletter\n"
        rules = with_rules_file(review_db(receipts(10)), text=text)
        code, _, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 2, err
        assert "does not read back" in err
        assert rules.read_text() == text

    def test_inline_rules_are_refused(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(receipts(10), sender_rules={"old.example": "newsletter"})
        before = config.read_text()
        code, _, err = write_run(monkeypatch, capsys, config)
        assert code == 2
        assert "sender_rules_file" in err
        assert config.read_text() == before


# ------------------- additions only, the --write hint (gmail-llm-labeler-531)


ADDITIONS = (
    "# New rules only, for senders no rule covers: add them under sender_rules:. "
    "Your existing rules are kept.\n"
)


class TestAdditionsAndHint:
    def test_the_second_line_says_additions_only(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        out = compact(monkeypatch, capsys, review_db(receipts(2)))
        assert out.splitlines(keepends=True)[1] == ADDITIONS

    def test_the_last_line_counts_what_write_would_add(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        # shop.example, letters.example and pal@gmail.com pass the default
        # thresholds; tiny.example agrees 2/2 but has 2 messages: unsure.
        out = compact(monkeypatch, capsys, review_db(sure_mail(), personal_domains=["gmail.com"]))
        assert "#  tiny.example: marketing  # 2/2 · " in out
        assert out.endswith(
            "# --write would add these 3 rules (at least 10 messages and 80% agreement): "
            "run the same command with --write (gmail-llm review-senders --write, "
            "or task review-senders -- --write). It keeps a .bak and prints the diff.\n"
        )

    def test_the_count_follows_the_review_block(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        config = review_db(sure_mail(), personal_domains=["gmail.com"])
        data = yaml.safe_load(config.read_text())
        data["review"] = {"write_min_agreement": 0.6, "write_min_messages": 2}
        config.write_text(yaml.safe_dump(data))
        out = compact(monkeypatch, capsys, config)
        assert "\n# --write would add these 5 rules (at least 2 messages and 60% agreement)" in out

    def test_one_rule_is_this_rule(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        out = compact(monkeypatch, capsys, review_db(receipts(10)))
        assert "\n# --write would add this 1 rule (at least 10 messages and 80% agreement)" in out

    def test_too_few_messages_is_unsure_and_no_hint(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        out = compact(monkeypatch, capsys, review_db(receipts(2)))
        assert pasted(out) == {}
        assert "#  shop.example: transaction  # 2/2 · " in out
        assert "--write" not in out

    def test_nothing_sure_no_hint(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        out = compact(monkeypatch, capsys, review_db([mail("Hi", "pal@fresh.example")]))
        assert "--write" not in out

    def test_no_hint_with_write(self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap) -> None:
        rules = with_rules_file(review_db(receipts(10)))
        code, out, err = write_run(monkeypatch, capsys, rules.parent / "config.yaml")
        assert code == 0, err
        assert "--write would add" not in out

    def test_the_output_still_pastes(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        out = compact(monkeypatch, capsys, review_db(sure_mail(), personal_domains=["gmail.com"]))
        assert pasted(out) == {
            "shop.example": "transaction", "letters.example": "newsletter",
            "pal@gmail.com": "main",
        }


# ------------- one confidence rule for the listing and --write (3z7)


def seven_spothero() -> List[Dict[str, Any]]:
    return [mail(f"Parking {i}", "receipts@spothero.example", days_ago=1 + i / 10,
                 tags=["transaction"]) for i in range(7)]


class TestOneRule:
    def test_seven_of_seven_under_ten_is_unsure_and_not_written(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        rules = with_rules_file(review_db(seven_spothero()))
        config = rules.parent / "config.yaml"
        out = compact(monkeypatch, capsys, config)
        assert pasted(out) == {}
        assert "# ---- unsure: no category tag, under 80% agreement, or under 10 messages ----\n" in out
        assert "#  spothero.example: transaction  # 7/7 · " in out
        code, _, err = write_run(monkeypatch, capsys, config)
        assert code == 0, err
        assert rules.read_text() == RULES_TEXT

    def test_seven_of_seven_under_five_is_a_rule_and_written(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap
    ) -> None:
        rules = with_rules_file(
            review_db(seven_spothero()),
            review={"write_min_agreement": 0.8, "write_min_messages": 5},
        )
        config = rules.parent / "config.yaml"
        out = compact(monkeypatch, capsys, config)
        assert pasted(out) == {"spothero.example": "transaction"}
        code, _, err = write_run(monkeypatch, capsys, config)
        assert code == 0, err
        assert "  spothero.example: transaction  # 7/7\n" in rules.read_text()

    @pytest.mark.parametrize("review", [
        None,
        {"write_min_agreement": 0.8, "write_min_messages": 2},
        {"write_min_agreement": 0.6, "write_min_messages": 2},
        {"write_min_agreement": 0.95, "write_min_messages": 1},
    ])
    @pytest.mark.parametrize("min_count", ["1", "3", "10"])
    def test_the_listing_is_what_write_appends(
        self, review_db: ReviewDb, monkeypatch: MP, capsys: Cap,
        review: Dict[str, Any] | None, min_count: str,
    ) -> None:
        rules = with_rules_file(
            review_db(sure_mail() + seven_spothero(), personal_domains=["gmail.com"]),
            review=review,
        )
        config = rules.parent / "config.yaml"
        listed = pasted(compact(monkeypatch, capsys, config, "--min-count", min_count))
        code, _, err = write_run(monkeypatch, capsys, config, "--min-count", min_count)
        assert code == 0, err
        got = dict(load_label_file(str(config)).pipeline.transform.sender_rules)
        assert {k: v for k, v in got.items() if k not in OLD_RULES} == listed
