"""The golden record (tests/helpers/golden.py) is a safety net only if it
covers every corpus message and every decision path."""

import json

from tests.helpers.corpus import CORPUS
from tests.helpers.golden import GOLDEN_FILE


def test_golden_covers_every_corpus_message() -> None:
    golden = json.loads(GOLDEN_FILE.read_text())
    assert set(golden) == set(CORPUS)


def test_golden_covers_rule_llm_and_escalation() -> None:
    golden = json.loads(GOLDEN_FILE.read_text())
    sources = {d["source"] for d in golden.values() if "source" in d}
    assert sources == {"rule", "llm", "escalated"}
    assert golden["cold_outreach"]["actions"]["archive"] is True
