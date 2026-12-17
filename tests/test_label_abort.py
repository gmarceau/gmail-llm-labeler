"""'label' stops after N consecutive LLM failures (bead gmail-llm-labeler-9fs.4.3, slice 2c).

transform.max_consecutive_failures (default 5) bounds how long a run spends on
a dead or wedged LLM: after that many classifications fail in a row, 'label'
stops, leaves the rest of the mail untouched for the next run, keeps what it
already wrote, and exits non-zero so the cycle script can alert. Only a
successful LLM answer resets the streak: a sender-rule message asks no LLM, so
it says nothing about whether the LLM is back.

The throwaway corpus is labeled newest first: bad_filename, two_files,
transaction, tab_routed (LLM), sender_rule (rule), cold_outreach (LLM,
escalated), personal (LLM).
"""

from pathlib import Path
from typing import Dict, Set

import pytest
import yaml

from email_labeler.label_config import LabelTransform
from tests.helpers.corpus import CORPUS, NotmuchCorpus
from tests.helpers.fake_llm import FakeLLMServer, FakeReply
from tests.test_label_dry_run import run_cli, run_cli_err

pytestmark = pytest.mark.notmuch

FAIL = FakeReply(status=500)
ORDER = [
    "bad_filename",
    "two_files",
    "transaction",
    "tab_routed",
    "sender_rule",
    "cold_outreach",
    "personal",
]


@pytest.fixture
def config_n2(config_file: Path) -> Path:
    """The label config with max_consecutive_failures: 2."""
    data = yaml.safe_load(config_file.read_text())
    data["pipeline"]["transform"]["max_consecutive_failures"] = 2
    config_file.write_text(yaml.safe_dump(data))
    return config_file


def _labeled(notmuch_db: NotmuchCorpus, before: Dict[str, Set[str]]) -> Set[str]:
    """The corpus keys whose tags changed."""
    return {key for key in ORDER if notmuch_db.tags(key) != before[key]}


def test_default_is_five() -> None:
    assert LabelTransform(model="m", categories=["main"]).max_consecutive_failures == 5


def test_must_be_at_least_one() -> None:
    with pytest.raises(ValueError):
        LabelTransform(model="m", categories=["main"], max_consecutive_failures=0)


def test_abort_keeps_earlier_successes_and_leaves_the_rest(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_n2: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = {key: notmuch_db.tags(key) for key in CORPUS}
    ollama.script(["main"])  # bad_filename succeeds
    ollama.answer_by(lambda _: FAIL)  # then the LLM is down

    code, out, err = run_cli_err(monkeypatch, capsys, "label", "--config", str(config_n2))

    assert code == 2  # stopped: the run could not do its job
    assert "2 consecutive" in err
    assert _labeled(notmuch_db, before) == {"bad_filename"}
    assert "main" in notmuch_db.tags("bad_filename")
    assert out.count("-- id:") == 1  # only what it wrote
    assert ollama.request_count == 3  # bad_filename, two_files, transaction; then stopped


def test_isolated_failures_do_not_abort(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_n2: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = {key: notmuch_db.tags(key) for key in CORPUS}
    ollama.script([FAIL, "main", FAIL])  # bad_filename and transaction fail, apart

    code, _ = run_cli(monkeypatch, capsys, "label", "--config", str(config_n2))

    assert code == 1  # finished, but some mail is left untagged
    assert _labeled(notmuch_db, before) == set(ORDER) - {"bad_filename", "transaction"}


def test_a_sender_rule_does_not_reset_the_streak(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_n2: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = {key: notmuch_db.tags(key) for key in CORPUS}
    ollama.script(["main", "main", "transaction", FAIL])  # tab_routed fails
    ollama.answer_by(lambda _: FAIL)  # cold_outreach fails too, after the rule message

    code, _, err = run_cli_err(monkeypatch, capsys, "label", "--config", str(config_n2))

    assert code == 2
    assert "2 consecutive" in err
    # personal (after cold_outreach) is left for the next run
    assert _labeled(notmuch_db, before) == {"bad_filename", "two_files", "transaction", "sender_rule"}
