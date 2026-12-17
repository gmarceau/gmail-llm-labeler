"""'label --dry-run' end to end (bead gmail-llm-labeler-cdj.4, slice 1).

The CLI main() runs on the throwaway notmuch database (tests/helpers/corpus.py)
with the real LLMService calling the fake ollama server. It must print the
notmuch tag --batch lines of tests/golden/dry_run.txt, agree with the old
pipeline's decisions (tests/golden/decisions.json), and write no tag.

To regenerate the golden dry-run file after a deliberate change:
    UPDATE_GOLDEN=1 venv/bin/python -m pytest --no-cov tests/test_label_dry_run.py
"""

import json
import os
import sys
from pathlib import Path

import pytest
import yaml

import email_labeler.llm_service as llm_service_module
from email_labeler.pipeline import cli
from email_labeler.tag_lines import TagDecision, render
from tests.helpers.corpus import CORPUS, LIEER_ACCOUNT
from tests.test_golden_decisions import CONFIG_FILE, GOLDEN_FILE, _stub_llm

GOLDEN_DRY_RUN = Path(__file__).parent / "golden" / "dry_run.txt"

pytestmark = pytest.mark.notmuch


@pytest.fixture
def config_file(tmp_path):
    """The golden config, plus where lieer's Maildir is in the throwaway database."""
    data = yaml.safe_load(CONFIG_FILE.read_text())
    data["pipeline"]["extract"] = {"lieer_maildir": f"{LIEER_ACCOUNT}/mail"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture
def ollama(fake_llm, monkeypatch):
    monkeypatch.setattr(llm_service_module, "OLLAMA_BASE_URL", fake_llm.ollama_base_url)
    _stub_llm(fake_llm)
    return fake_llm


def run_cli(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["gmail-pipeline", *args])
    code = cli.main()
    return code, capsys.readouterr().out


def _newest_first(keys):
    return sorted(keys, key=lambda k: CORPUS[k].date, reverse=True)


def test_label_dry_run_prints_the_golden_lines(notmuch_db, ollama, config_file, monkeypatch, capsys):
    code, out = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 0

    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN_DRY_RUN.write_text(out)
    assert GOLDEN_DRY_RUN.exists(), f"run with UPDATE_GOLDEN=1 to write {GOLDEN_DRY_RUN}"
    assert out == GOLDEN_DRY_RUN.read_text()
    assert ollama.unscripted == 0


def test_label_dry_run_agrees_with_the_old_pipeline(
    notmuch_db, ollama, config_file, monkeypatch, capsys
):
    code, out = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 0

    golden = json.loads(GOLDEN_FILE.read_text())
    decided = _newest_first(k for k, d in golden.items() if "category" in d)
    expected = []
    for key in decided:
        d = golden[key]
        expected += render(
            TagDecision.from_actions(
                CORPUS[key].message_id, d["category"], d["source"], CORPUS[key].subject, d["actions"]
            )
        )
    assert out.splitlines() == expected


def test_label_dry_run_writes_no_tag(notmuch_db, ollama, config_file, monkeypatch, capsys):
    before = notmuch_db.run("dump")
    code, _ = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 0
    assert notmuch_db.run("dump") == before


def test_label_dry_run_limit_counts_messages(notmuch_db, ollama, config_file, monkeypatch, capsys):
    code, out = run_cli(
        monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run", "--limit", "2"
    )
    assert code == 0
    full = GOLDEN_DRY_RUN.read_text().splitlines()
    assert out.splitlines() == full[:4]  # two messages, two lines each


def test_label_without_dry_run_is_refused_in_this_slice(
    notmuch_db, ollama, config_file, monkeypatch, capsys, caplog
):
    before = notmuch_db.run("dump")
    code, out = run_cli(monkeypatch, capsys, "label", "--config", str(config_file))
    assert code != 0
    assert out == ""
    assert "--dry-run" in caplog.text
    assert ollama.request_count == 0
    assert notmuch_db.run("dump") == before


def test_label_needs_lieer_maildir(notmuch_db, ollama, tmp_path, monkeypatch, capsys, caplog):
    path = tmp_path / "no-lieer.yaml"
    path.write_text(CONFIG_FILE.read_text())
    code, out = run_cli(monkeypatch, capsys, "label", "--config", str(path), "--dry-run")
    assert code != 0
    assert out == ""
    assert "lieer_maildir" in caplog.text
    assert ollama.request_count == 0


def test_llm_failure_skips_that_message_and_exits_nonzero(
    notmuch_db, ollama, config_file, monkeypatch, capsys
):
    from tests.helpers.fake_llm import FakeReply

    ollama.script([FakeReply(status=500)])  # the newest message (bad_filename) fails
    code, out = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 1
    full = GOLDEN_DRY_RUN.read_text().splitlines()
    assert out.splitlines() == full[2:]


def test_unknown_action_is_a_config_error():
    from email_labeler.config import ConfigError
    from email_labeler.label import decision_for
    from email_labeler.pipeline.config import LoadConfig

    load = LoadConfig(category_actions={"main": ["apply_label", "teleport"]})
    with pytest.raises(ConfigError, match="teleport"):
        decision_for("x@y", "s", "main", "llm", load)


def test_label_writes_the_llm_logs_to_the_configs_paths(
    notmuch_db, ollama, config_file, tmp_path, monkeypatch, capsys
):
    """The LLM logs go where --config's paths: block says, not to the paths
    config.py resolved at import from CONFIG_FILE (bead gmail-llm-labeler-cdj.7).

    The autouse isolate_llm_logs fixture points the import-time defaults at
    tmp_path; they must stay untouched.
    """
    from tests.helpers.fake_llm import FakeReply

    for key in ("LLM_LOG_FILE", "ERROR_LOG_FILE", "DATABASE_FILE", "PIPELINE_LOG_DIR"):
        monkeypatch.delenv(key, raising=False)
    logs = tmp_path / "from-config"
    data = yaml.safe_load(config_file.read_text())
    data["paths"] = {
        "database_file": str(logs / "db.sqlite"),
        "llm_log_file": str(logs / "llm.json"),
        "error_log_file": str(logs / "errors.log"),
        "test_output_file": str(logs / "test.csv"),
        "test_summary_file": str(logs / "summary.json"),
        "pipeline_log_dir": str(logs / "run-logs"),
    }
    config_file.write_text(yaml.safe_dump(data))
    ollama.script([FakeReply(status=500)])  # one failure, so the error log is written too

    code, _ = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 1

    assert (logs / "llm.json").read_text().strip()
    assert (logs / "errors.log").read_text().strip()
    assert not Path(llm_service_module.LLM_LOG_FILE).exists()
    assert not Path(llm_service_module.ERROR_LOG_FILE).exists()
