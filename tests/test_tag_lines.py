"""Unit tests for email_labeler.tag_lines: decision -> `notmuch tag --batch` lines.

Bead gmail-llm-labeler-cdj.3 (slice 1c of epic 9fs). Pure, no I/O. The golden
decisions of the old pipeline (tests/golden/decisions.json) must render to the
lines pinned at the bottom of this file.
"""

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from email_labeler.tag_lines import (
    TAB_TAGS,
    TagDecision,
    encode_tag,
    quote_id_query,
    render,
    render_comment,
    render_tag_line,
)
from tests.helpers.corpus import CORPUS

GOLDEN_FILE = Path(__file__).parent / "golden" / "decisions.json"


def _decision(**overrides: Any) -> TagDecision:
    fields: Dict[str, Any] = {
        "message_id": "m@x.test",
        "category": "main",
        "source": "llm",
        "subject": "Hi",
    }
    fields.update(overrides)
    return TagDecision(**fields)


# --- one test per action ---------------------------------------------------


def test_category_only_adds_the_category_tag() -> None:
    assert render_tag_line(_decision()) == "+main -- id:m@x.test"


def test_archive_removes_inbox() -> None:
    assert render_tag_line(_decision(archive=True)) == "+main -inbox -- id:m@x.test"


def test_mark_as_read_removes_unread() -> None:
    assert render_tag_line(_decision(mark_as_read=True)) == "+main -unread -- id:m@x.test"


def test_star_adds_flagged() -> None:
    assert render_tag_line(_decision(star=True)) == "+main +flagged -- id:m@x.test"


@pytest.mark.parametrize(
    "tab, line",
    [
        ("primary", "+main +personal -updates -forums -promotions -social -- id:m@x.test"),
        ("updates", "+main +updates -personal -forums -promotions -social -- id:m@x.test"),
        ("forums", "+main +forums -personal -updates -promotions -social -- id:m@x.test"),
        ("promotions", "+main +promotions -personal -updates -forums -social -- id:m@x.test"),
        ("social", "+main +social -personal -updates -forums -promotions -- id:m@x.test"),
    ],
)
def test_tab_adds_its_tag_and_removes_the_other_four(tab: str, line: str) -> None:
    # Gmail's tabs are exclusive: it drops the old tab when a new one is set. Say so
    # in the line, so lieer does not see a local/remote conflict on the old tab tag.
    assert render_tag_line(_decision(tab=tab)) == line


@pytest.mark.parametrize("tab", sorted(TAB_TAGS))
def test_tab_removes_exactly_the_other_tab_tags(tab: str) -> None:
    changes = render_tag_line(_decision(tab=tab)).split(" -- ")[0].split()
    removed = {c[1:] for c in changes if c.startswith("-")}
    assert removed == set(TAB_TAGS.values()) - {TAB_TAGS[tab]}
    assert f"+{TAB_TAGS[tab]}" in changes


def test_no_tab_leaves_the_tab_tags_alone() -> None:
    line = render_tag_line(_decision(archive=True, star=True))
    assert not any(f" -{tag} " in line for tag in TAB_TAGS.values())


def test_tab_table_is_the_lieer_one() -> None:
    assert TAB_TAGS == {
        "primary": "personal",
        "updates": "updates",
        "forums": "forums",
        "promotions": "promotions",
        "social": "social",
    }


def test_unknown_tab_is_rejected() -> None:
    with pytest.raises(ValueError, match="tab"):
        render_tag_line(_decision(tab="spam"))


def test_every_action_together_in_a_fixed_order() -> None:
    line = render_tag_line(
        _decision(
            category="newsletter",
            labels=("newsletter", "extra"),
            tab="forums",
            star=True,
            archive=True,
            mark_as_read=True,
        )
    )
    assert line == (
        "+newsletter +extra +forums +flagged"
        " -personal -updates -promotions -social -inbox -unread -- id:m@x.test"
    )


def test_extra_labels_are_added_once_and_the_category_comes_first() -> None:
    line = render_tag_line(_decision(category="main", labels=("other", "main", "other")))
    assert line == "+main +other -- id:m@x.test"


def test_cold_outreach_keeps_label_and_archive() -> None:
    line = render_tag_line(
        _decision(category="cold-outreach", labels=("cold-outreach",), archive=True)
    )
    assert line == "+cold-outreach -inbox -- id:m@x.test"


def test_render_puts_the_comment_line_before_the_tag_line() -> None:
    lines = render(_decision(category="transaction", source="rule", subject="Your receipt"))
    assert lines == ["# transaction rule Your receipt", "+transaction -- id:m@x.test"]


# --- escaping: tags ----------------------------------------------------------


def test_plain_tag_is_not_encoded() -> None:
    assert encode_tag("cold-outreach") == "cold-outreach"


@pytest.mark.parametrize(
    "tag, encoded",
    [
        ("a b", "a%20b"),
        ("100%", "100%25"),
        ('say "hi"', "say%20%22hi%22"),
        ("café", "caf%C3%A9"),
        ("#x", "%23x"),
        ("tab\tx", "tab%09x"),
    ],
)
def test_tag_special_characters_are_hex_encoded(tag: str, encoded: str) -> None:
    assert encode_tag(tag) == encoded


@pytest.mark.parametrize("tag", ["", "a\nb", "a\rb", "a\x00b"])
def test_empty_tag_or_line_break_in_tag_is_rejected(tag: str) -> None:
    with pytest.raises(ValueError):
        encode_tag(tag)


def test_category_with_a_space_is_encoded_in_the_line() -> None:
    assert render_tag_line(_decision(category="low prio")) == "+low%20prio -- id:m@x.test"


# --- escaping: message id query ----------------------------------------------


def test_plain_id_is_not_quoted() -> None:
    assert quote_id_query("abc.123@mail.example.com") == "id:abc.123@mail.example.com"


@pytest.mark.parametrize(
    "message_id, query",
    [
        ("a b@x", 'id:"a b@x"'),
        ("a)b@x", 'id:"a)b@x"'),
        ('"q"@x', 'id:"""q""@x"'),
        ("a\tb@x", 'id:"a\tb@x"'),
    ],
)
def test_id_needing_quotes_is_quoted_xapian_style(message_id: str, query: str) -> None:
    assert quote_id_query(message_id) == query


def test_inner_double_quote_not_at_start_is_left_alone() -> None:
    # Xapian needs quoting only for whitespace, ')' or a leading '"'.
    assert quote_id_query('a"b@x') == 'id:a"b@x'


def test_percent_in_id_is_not_hex_encoded() -> None:
    # Only tags are hex-decoded by notmuch; the query is taken literally.
    assert quote_id_query("100%@x") == "id:100%@x"


@pytest.mark.parametrize("message_id", ["", "a\nb@x", "a\rb@x", "a\x00b@x", "<a@x>"])
def test_unusable_id_is_rejected(message_id: str) -> None:
    with pytest.raises(ValueError):
        quote_id_query(message_id)


# --- the comment line ----------------------------------------------------------


def test_comment_line_flattens_line_breaks_in_the_subject() -> None:
    comment = render_comment(_decision(subject="Re: hello\r\n  world\nagain"))
    assert comment == "# main llm Re: hello world again"


def test_comment_line_with_empty_subject_has_no_trailing_space() -> None:
    assert render_comment(_decision(subject="")) == "# main llm"


def test_comment_line_keeps_odd_characters_since_notmuch_ignores_it() -> None:
    assert render_comment(_decision(subject='50% "off" #1')) == '# main llm 50% "off" #1'


# --- the golden decisions --------------------------------------------------------

EXPECTED_GOLDEN_LINES = {
    "bad_filename": [
        "# main llm Package left at my door",
        "+main +personal -updates -forums -promotions -social -- id:bad-filename@corpus.test",
    ],
    "cold_outreach": [
        "# cold-outreach escalated Head of Engineering opportunity at a Series A startup",
        "+cold-outreach -inbox -- id:cold-outreach@corpus.test",
    ],
    "personal": [
        "# main llm Dinner Saturday?",
        "+main +personal -updates -forums -promotions -social -- id:personal@corpus.test",
    ],
    "sender_rule": [
        "# newsletter rule New post: notes on gardening",
        "+newsletter +forums -personal -updates -promotions -social -- id:sender-rule@corpus.test",
    ],
    "tab_routed": [
        "# marketing llm 48-hour sale: 30% off everything",
        "+marketing +updates -personal -forums -promotions -social -- id:tab-routed@corpus.test",
    ],
    "transaction": [
        "# transaction llm Your receipt for order #12345",
        "+transaction +updates -personal -forums -promotions -social -- id:transaction@corpus.test",
    ],
    "two_files": [
        "# main llm Notes from today",
        "+main +personal -updates -forums -promotions -social -- id:two-files@corpus.test",
    ],
}


def test_golden_decisions_render_to_the_expected_lines() -> None:
    golden = json.loads(GOLDEN_FILE.read_text())
    rendered = {}
    for key, entry in golden.items():
        if "skipped" in entry:
            continue
        msg = CORPUS[key]
        rendered[key] = render(
            TagDecision.from_actions(
                message_id=msg.message_id,
                category=entry["category"],
                source=entry["source"],
                subject=msg.subject,
                actions=entry["actions"],
            )
        )
    assert rendered == EXPECTED_GOLDEN_LINES
