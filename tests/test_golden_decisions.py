"""Golden record of the OLD pipeline's decisions on the synthetic corpus.

Bead gmail-llm-labeler-9fs.7.3 (slice 0 of epic 9fs). The old extract ->
transform -> load stages run on the messages of tests/helpers/corpus.py, with:

- the LLM stubbed by the fake ollama server (tests/helpers/fake_llm.py): the
  real LLMService makes real HTTP calls to 127.0.0.1;
- Gmail stubbed by a recording EmailProcessor: what the load stage would have
  done to each message (label, archive, tab, star, mark read) is recorded;
- the transform and load settings of production (tests/golden/old_pipeline_config.yaml).

Per message the golden file holds the category, where it came from (rule: a
sender rule, no LLM call; llm: one LLM call; escalated: a second call with the
body head) and the actions. Slices 1 and 2 must reproduce tests/golden/decisions.json.

To regenerate after a deliberate change:
    UPDATE_GOLDEN=1 venv/bin/python -m pytest --no-cov tests/test_golden_decisions.py
"""

import json
import os
from email import message_from_bytes, policy
from pathlib import Path
from typing import Any, Dict, List, Optional

import pydash
import pytest

import email_labeler.ollama_backend as ollama_backend_module
import email_labeler.pipeline.load_stage as load_stage_module
from email_labeler.database import EmailDatabase
from email_labeler.email_processor import EmailProcessor
from email_labeler.gmail_utils import CLASSIFICATION_HEADER_NAMES
from email_labeler.pipeline.base import PipelineContext
from email_labeler.pipeline.config import GMAIL_TAB_LABEL_IDS, PipelineConfig
from email_labeler.pipeline.extract_stage import ExtractStage
from email_labeler.pipeline.load_stage import LoadStage
from email_labeler.pipeline.transform_stage import TransformStage
from tests.helpers.corpus import CORPUS, CorpusMessage, render

GOLDEN_DIR = Path(__file__).parent / "golden"
GOLDEN_FILE = GOLDEN_DIR / "decisions.json"
CONFIG_FILE = GOLDEN_DIR / "old_pipeline_config.yaml"

# Messages the old pipeline never saw, and why. Its input was a Gmail query
# (production: in:inbox minus every category label), not the Maildir.
NOT_SELECTED = {
    "already_categorized": "already carries a category label; the Gmail query excluded it",
    "outside_lieer": "not Gmail mail (another Maildir); the old pipeline read only Gmail",
}

# What the stub answers on the header-only first pass when it differs from
# llm_category: a recruiter whose headers look personal gets `main`, which is
# the leak escalation exists for; with the body head it gets llm_category.
FIRST_PASS_ANSWER = {"cold_outreach": "main"}

_TAB_BY_LABEL_ID = {label_id: tab for tab, label_id in GMAIL_TAB_LABEL_IDS.items()}


def _gmail_id(key: str, msg: CorpusMessage) -> str:
    """The id the old pipeline would have had: the Gmail id, else a stand-in."""
    return msg.gmail_id or f"no-gmail-id:{key}"


def _gmail_email_data(key: str, msg: CorpusMessage) -> Dict[str, Any]:
    """The dict gmail_utils.get_email_content returned for this message (format=full)."""
    parsed = message_from_bytes(render(msg), policy=policy.default)
    header_dict = {name.lower(): str(value) for name, value in parsed.items()}
    headers = pydash.pick(header_dict, CLASSIFICATION_HEADER_NAMES)
    body = parsed.get_body(preferencelist=("plain", "html")).get_content()
    return {
        "id": _gmail_id(key, msg),
        "labels": ["INBOX", "UNREAD"],
        "snippet": body[:100],
        "subject": header_dict.get("subject", ""),
        "from": header_dict.get("from", ""),
        "to": header_dict.get("to", ""),
        "date": header_dict.get("date", ""),
        "headers": headers,
        "body": body,
        "has_unsubscribe": "unsubscribe" in body.lower() or "list-unsubscribe" in headers,
    }


class RecordingGmail(EmailProcessor):
    """An EmailProcessor that records Gmail writes instead of making them."""

    def __init__(self, inbox: List[Dict[str, Any]]):
        super().__init__(lazy_init=True)  # never builds a Gmail client
        self.inbox = inbox
        self.label_names: Dict[str, str] = {}  # label id -> name
        self.writes: Dict[str, Dict[str, Any]] = {}

    def _for(self, email_id: str) -> Dict[str, Any]:
        return self.writes.setdefault(
            email_id,
            {"labels": [], "archive": False, "tab": None, "star": False, "mark_as_read": False},
        )

    def fetch_emails_from_gmail(self, query, limit=None, include_body=False):
        assert include_body, "escalation needs bodies; the old extract must ask for them"
        return list(self.inbox)

    def get_or_create_label(self, label_name: str) -> Optional[str]:
        label_id = f"Label_{label_name}"
        self.label_names[label_id] = label_name
        return label_id

    def add_labels_to_email(self, email_id: str, label_ids: List[str]) -> bool:
        self._for(email_id)["labels"].extend(self.label_names[i] for i in label_ids)
        return True

    def remove_from_inbox(self, email_id: str) -> bool:
        self._for(email_id)["archive"] = True
        return True

    # Module-level gmail_utils calls the load stage makes with self.email_processor.gmail.
    def gmail_add_labels(self, gmail, email_id, label_ids, remove_label_ids=None) -> bool:
        for label_id in label_ids:
            if label_id == "STARRED":
                self._for(email_id)["star"] = True
            else:
                self._for(email_id)["tab"] = _TAB_BY_LABEL_ID[label_id]
        return True

    def gmail_mark_as_read(self, gmail, email_id) -> bool:
        self._for(email_id)["mark_as_read"] = True
        return True


def _stub_llm(fake_llm) -> None:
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


def run_old_pipeline(fake_llm, monkeypatch, tmp_path: Path) -> Dict[str, Any]:
    """Run the old stages on the corpus; return the decision record per corpus key.
    ExtractStage saves each email it reads, so it gets a database in tmp_path:
    without one it falls back to the live database (bead 9fs.13)."""
    monkeypatch.setattr(ollama_backend_module, "OLLAMA_BASE_URL", fake_llm.ollama_base_url)
    _stub_llm(fake_llm)

    config = PipelineConfig.from_yaml(str(CONFIG_FILE))
    context = PipelineContext.create(config=config)

    database = EmailDatabase(database_file=str(tmp_path / "email_pipeline.db"))
    decisions: Dict[str, Any] = {}
    for key, msg in CORPUS.items():
        if key in NOT_SELECTED:
            decisions[key] = {"skipped": NOT_SELECTED[key]}
            continue

        # One message per run, so the LLM request count belongs to this message.
        gmail = RecordingGmail([_gmail_email_data(key, msg)])
        monkeypatch.setattr(load_stage_module, "add_labels_to_email", gmail.gmail_add_labels)
        monkeypatch.setattr(load_stage_module, "mark_as_read", gmail.gmail_mark_as_read)

        requests_before = fake_llm.request_count
        records = ExtractStage(config.extract, email_processor=gmail, database=database).execute(
            None, context
        )
        enriched = TransformStage(config.transform, email_processor=gmail).execute(
            records, context
        )
        results = LoadStage(config.load, email_processor=gmail).execute(enriched, context)
        llm_calls = fake_llm.request_count - requests_before

        assert len(enriched) == 1 and len(results) == 1, f"{key}: {context.errors}"
        assert results[0].success, f"{key}: {results[0].errors}"
        decisions[key] = {
            "category": enriched[0].category,
            "source": {0: "rule", 1: "llm", 2: "escalated"}[llm_calls],
            "actions": gmail.writes.get(_gmail_id(key, msg), {}),
        }

    assert fake_llm.unscripted == 0
    assert not context.errors, context.errors
    return decisions


def test_old_pipeline_matches_golden_decisions(fake_llm, monkeypatch, tmp_path):
    decisions = run_old_pipeline(fake_llm, monkeypatch, tmp_path)

    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN_FILE.write_text(json.dumps(decisions, indent=2, sort_keys=True) + "\n")

    assert GOLDEN_FILE.exists(), f"no golden file; run with UPDATE_GOLDEN=1 to write {GOLDEN_FILE}"
    golden = json.loads(GOLDEN_FILE.read_text())
    assert decisions == golden


def test_golden_covers_every_corpus_message():
    golden = json.loads(GOLDEN_FILE.read_text())
    assert set(golden) == set(CORPUS)


def test_golden_covers_rule_llm_and_escalation():
    """The golden file is only a safety net if it exercises every decision path."""
    golden = json.loads(GOLDEN_FILE.read_text())
    sources = {d["source"] for d in golden.values() if "source" in d}
    assert sources == {"rule", "llm", "escalated"}
    assert golden["cold_outreach"]["actions"]["archive"] is True
