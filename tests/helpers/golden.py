"""The golden record: what the old pipeline decided for each corpus message.

tests/golden/decisions.json was recorded by running the old extract ->
transform -> load stages on tests/helpers/corpus.py (bead
gmail-llm-labeler-9fs.7.3), with the settings in tests/golden/label_config.yaml
and the LLM stubbed by stub_llm. The old stages are gone (cutover, bead
9fs.2.2), so the file is now a fixed record: 'label' must reproduce it
(test_label_dry_run, test_label_apply, test_tag_lines).

Per message it holds the category, where it came from (rule: a sender rule,
no LLM call; llm: one LLM call; escalated: a second call with the body head)
and the actions, or why the message was not selected ("skipped").
"""

from pathlib import Path
from typing import Any, Dict

from tests.helpers.corpus import CORPUS
from tests.helpers.fake_llm import FakeLLMServer

GOLDEN_DIR = Path(__file__).parent.parent / "golden"
GOLDEN_FILE = GOLDEN_DIR / "decisions.json"
CONFIG_FILE = GOLDEN_DIR / "label_config.yaml"

# What the stub answers on the header-only first pass when it differs from
# llm_category: a recruiter whose headers look personal gets `main`, which is
# the leak escalation exists for; with the body head it gets llm_category.
FIRST_PASS_ANSWER = {"cold_outreach": "main"}


def stub_llm(fake_llm: FakeLLMServer) -> None:
    """Answer each chat request from the corpus: find the message by its From line."""

    def answer(request_json: Dict[str, Any]) -> str:
        user = next(m["content"] for m in request_json["messages"] if m["role"] == "user")
        matches = [k for k, m in CORPUS.items() if f"From: {m.sender}\n" in user]
        assert len(matches) == 1, f"stub cannot tell which message this is: {matches}"
        key = matches[0]
        msg = CORPUS[key]
        assert msg.llm_category is not None, f"{key}: the LLM must not be asked"
        body_shown = msg.body.strip().splitlines()[0] in user
        if not body_shown and key in FIRST_PASS_ANSWER:
            return FIRST_PASS_ANSWER[key]
        return msg.llm_category

    fake_llm.answer_by(answer)
