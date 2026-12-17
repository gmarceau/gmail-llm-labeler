"""Unit tests for email_labeler.classify: the classification logic, no I/O.

The LLM is a plain function that records what it was asked and answers from a
list; nothing here touches the network, Gmail or notmuch. TransformStage's own
tests (tests/test_pipeline_stages.py) keep guarding the same logic through the
old stage until the cutover.
"""

from typing import Any, Dict, List, Tuple

import pytest

from email_labeler import classify
from email_labeler.pipeline.base import EmailRecord
from email_labeler.pipeline.config import EscalationConfig, TransformConfig

RECRUITER_BODY = (
    "Hi Guillaume\n\nWe are a Series A stealth startup backed by Sequoia\n"
    "Happy to offer equity and a $5k referral bonus\nAre you open to a brief chat?\nThanks\nKenn"
)


def _config(**overrides: Any) -> TransformConfig:
    """Production-shaped transform config (see conftest.production_like_config)."""
    values: Dict[str, Any] = {
        "categories": ["transaction", "newsletter", "marketing", "cold-outreach", "main"],
        "personal_domains": ["gmail.com"],
        "sender_rules": {},
        "llm_body_mode": "none",
        "escalation": EscalationConfig(),
    }
    values.update(overrides)
    return TransformConfig(**values)


def _email(**overrides: Any) -> EmailRecord:
    values: Dict[str, Any] = {
        "id": "e1",
        "subject": "Guillaume, love your background!",
        "sender": "Kenn Peters <kenn@thalolabs.com>",
        "content": RECRUITER_BODY,
        "received_date": "2024-01-01T10:00:00Z",
        "headers": {"return-path": "<kenn@thalolabs.com>"},
    }
    values.update(overrides)
    return EmailRecord(**values)


class FakeLLM:
    """Answers from a list and records each prompt it was given."""

    def __init__(self, *answers: Tuple[str, str]) -> None:
        self.answers = list(answers)
        self.prompts: List[str] = []

    def __call__(self, content: str) -> Tuple[str, str]:
        self.prompts.append(content)
        return self.answers.pop(0)


def identity(text: str) -> str:
    return text


class TestStripHtml:
    def test_tags_removed_and_whitespace_collapsed(self) -> None:
        assert classify.strip_html("<p>Hello</p>\n\n<b>world</b>") == "Hello world"

    def test_image_placeholders_by_size(self) -> None:
        html = (
            '<img width="1" height="1">'
            '<img width="600" height="300">'
            '<img width="100" height="50">'
            '<img width="100%" height="50">'
            '<img alt="logo">'
            "<img>"
        )
        assert classify.strip_html(html) == (
            "[TRACKING-PIXEL] [LARGE-IMAGE 600x300] [IMAGE 100x50] "
            "[IMAGE 100%x50] [IMAGE: logo] [IMAGE]"
        )

    def test_plain_text_image_marker_normalized(self) -> None:
        assert classify.strip_html("see [image: Company Logo] here") == "see [IMAGE: Company Logo] here"


class TestSenderRule:
    def test_address_rule_wins_over_domain_rule(self) -> None:
        rules = {"kenn@thalolabs.com": "cold-outreach", "thalolabs.com": "newsletter"}
        assert classify.sender_rule(_email().sender, rules) == ("kenn@thalolabs.com", "cold-outreach")

    def test_domain_rule(self) -> None:
        assert classify.sender_rule("x@news.substack.com", {"substack.com": "newsletter"}) == (
            "substack.com",
            "newsletter",
        )

    def test_no_rule(self) -> None:
        assert classify.sender_rule("x@example.com", {"substack.com": "newsletter"}) is None


class TestRuledOrPersonal:
    @pytest.mark.parametrize(
        "sender, expected",
        [
            ("friend@gmail.com", True),  # personal domain
            ("kenn@thalolabs.com", True),  # address rule
            ("a@repucci.org", True),  # domain rule
            ("b@unknown.io", False),
        ],
    )
    def test_gate(self, sender: str, expected: bool) -> None:
        config = _config(sender_rules={"kenn@thalolabs.com": "main", "repucci.org": "main"})
        assert classify.is_ruled_or_personal_sender(sender, config) is expected


class TestBuildEmailContent:
    def test_header_only_strips_reply_prefix_and_adds_signals(self) -> None:
        email = _email(subject="Re: Fwd: Guillaume, love your background!", sender="Kenn <kenn@talent-gtm.com>")
        content, signals = classify.build_email_content(email, _config(), strip=identity)
        assert content.startswith("Subject: Guillaume, love your background!\nFrom: Kenn <kenn@talent-gtm.com>\n")
        assert signals is True
        assert "Signals" in content
        assert "Series A" not in content

    def test_personal_sender_gets_no_signals(self) -> None:
        content, signals = classify.build_email_content(
            _email(sender="friend@gmail.com"), _config(), strip=identity
        )
        assert signals is False
        assert "Signals" not in content

    def test_head_mode_keeps_first_lines(self) -> None:
        content, _ = classify.build_email_content(
            _email(), _config(llm_body_mode="head", llm_body_head_lines=3), strip=identity
        )
        assert "We are a Series A stealth startup" in content
        assert "Are you open to a brief chat?" not in content

    def test_override_of_mode_and_lines(self) -> None:
        content, _ = classify.build_email_content(
            _email(), _config(), body_mode="head", body_head_lines=1, strip=identity
        )
        assert content.endswith("\n\nHi Guillaume")

    def test_full_mode_truncates_long_body(self) -> None:
        email = _email(content="a" * 700 + "z" * 300)
        content, _ = classify.build_email_content(
            email, _config(llm_body_mode="full", max_content_length=100), strip=identity
        )
        assert content.endswith("a" * 70 + "\n\n...[middle content truncated]...\n\n" + "z" * 30)

    def test_default_strip_is_strip_html(self) -> None:
        content, _ = classify.build_email_content(
            _email(content="<p>Hello</p><p>there</p>"), _config(llm_body_mode="head")
        )
        assert content.endswith("\n\nHello there")


class TestSmartTruncate:
    def test_short_content_unchanged(self) -> None:
        assert classify.smart_truncate("abc", 10) == "abc"

    def test_keeps_70_percent_head_and_30_percent_tail(self) -> None:
        assert classify.smart_truncate("a" * 20 + "b" * 20, 10) == (
            "a" * 7 + "\n\n...[middle content truncated]...\n\n" + "b" * 3
        )


class TestShouldEscalate:
    def test_unruled_company_sender_with_body(self) -> None:
        assert classify.should_escalate(_email(), _config(), strip=identity) is True

    @pytest.mark.parametrize(
        "config_overrides, email_overrides",
        [
            ({"escalation": EscalationConfig(enabled=False)}, {}),
            ({"llm_body_mode": "head"}, {}),
            ({}, {"sender": "friend@gmail.com"}),
            ({"sender_rules": {"thalolabs.com": "main"}}, {}),
            ({}, {"sender": "no-address"}),
            ({}, {"content": "   "}),
        ],
    )
    def test_not_escalated(
        self, config_overrides: Dict[str, Any], email_overrides: Dict[str, Any]
    ) -> None:
        assert (
            classify.should_escalate(_email(**email_overrides), _config(**config_overrides), strip=identity)
            is False
        )

    def test_body_that_strips_to_nothing(self) -> None:
        assert classify.should_escalate(_email(content="<img>"), _config(), strip=lambda c: "") is False


class TestConfidence:
    @pytest.mark.parametrize(
        "category, explanation, expected",
        [
            ("main", "", 0.9),
            ("transaction", "", 0.9),
            ("newsletter", "", 0.7),
            ("Bills", "", 0.7),
            ("main", "x" * 40, 0.94),
            ("main", "x" * 250, 1.0),
            ("newsletter", "x" * 250, 0.9),
        ],
    )
    def test_confidence(self, category: str, explanation: str, expected: float) -> None:
        assert classify.calculate_confidence(category, explanation) == expected


class TestClassifyEmail:
    def test_sender_rule_skips_the_llm(self) -> None:
        llm = FakeLLM()
        counts: List[str] = []
        decision = classify.classify_email(
            _email(), _config(sender_rules={"thalolabs.com": "cold-outreach"}), llm, count=counts.append
        )
        assert decision == classify.Decision(
            category="cold-outreach", explanation="known sender: thalolabs.com", confidence=1.0, source="rule"
        )
        assert llm.prompts == []
        assert counts == ["transform_sender_shortcut"]

    def test_invalid_rule_category_falls_through_to_llm(self) -> None:
        llm = FakeLLM(("newsletter", "digest"))
        decision = classify.classify_email(
            _email(), _config(sender_rules={"kenn@thalolabs.com": "bogus", "thalolabs.com": "marketing"}), llm
        )
        # A matched-but-invalid address rule does not fall back to the domain rule.
        assert decision.source == "llm"
        assert decision.category == "newsletter"

    def test_llm_answer(self) -> None:
        llm = FakeLLM(("newsletter", "a digest"))
        counts: List[str] = []
        decision = classify.classify_email(_email(), _config(), llm, strip=identity, count=counts.append)
        assert decision.category == "newsletter"
        assert decision.explanation == "a digest"
        assert decision.source == "llm"
        assert decision.confidence == classify.calculate_confidence("newsletter", "a digest")
        assert len(llm.prompts) == 1
        assert counts == ["transform_llm_calls", "transform_signals_injected"]

    def test_main_from_unruled_company_sender_escalates_with_body_head(self) -> None:
        llm = FakeLLM(("main", "looks personal"), ("cold-outreach", "recruiter"))
        counts: List[str] = []
        config = _config(escalation=EscalationConfig(body_head_lines=3))
        decision = classify.classify_email(_email(), config, llm, strip=identity, count=counts.append)
        assert decision.category == "cold-outreach"
        assert decision.source == "escalated"
        assert "Series A" not in llm.prompts[0]
        assert "We are a Series A stealth startup" in llm.prompts[1]
        assert "Are you open to a brief chat?" not in llm.prompts[1]
        assert counts[-1] == "transform_escalation_second_pass"

    def test_main_from_personal_sender_is_final(self) -> None:
        llm = FakeLLM(("main", "a friend"))
        decision = classify.classify_email(_email(sender="friend@gmail.com"), _config(), llm, strip=identity)
        assert decision.category == "main"
        assert decision.source == "llm"
        assert len(llm.prompts) == 1

    def test_unknown_category_becomes_main(self) -> None:
        llm = FakeLLM(("Bills", "?"))
        decision = classify.classify_email(_email(sender="friend@gmail.com"), _config(), llm)
        assert decision.category == "main"
        assert decision.explanation == "?"
