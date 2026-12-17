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
from typing import Iterable, List, Tuple

import pytest
import yaml

import email_labeler.llm_service as llm_service_module
from email_labeler.pipeline import cli
from email_labeler.tag_lines import TagDecision, render
from tests.helpers.corpus import CORPUS, NotmuchCorpus
from tests.helpers.fake_llm import FakeLLMServer
from tests.test_golden_decisions import GOLDEN_FILE

GOLDEN_DRY_RUN = Path(__file__).parent / "golden" / "dry_run.txt"

pytestmark = pytest.mark.notmuch


def run_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> Tuple[int, str]:
    code, out, _ = run_cli_err(monkeypatch, capsys, *args)
    return code, out


def run_cli_err(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> Tuple[int, str, str]:
    """Like run_cli, with stderr too: where the entry point prints a CLIError."""
    monkeypatch.setattr(sys, "argv", ["gmail-pipeline", *args])
    code = cli.main()
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _newest_first(keys: Iterable[str]) -> List[str]:
    return sorted(keys, key=lambda k: CORPUS[k].date, reverse=True)


def test_label_dry_run_prints_the_golden_lines(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 0

    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN_DRY_RUN.write_text(out)
    assert GOLDEN_DRY_RUN.exists(), f"run with UPDATE_GOLDEN=1 to write {GOLDEN_DRY_RUN}"
    assert out == GOLDEN_DRY_RUN.read_text()
    assert ollama.unscripted == 0


def test_label_dry_run_agrees_with_the_old_pipeline(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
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


def test_label_dry_run_writes_no_tag(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = notmuch_db.run("dump")
    code, _ = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 0
    assert notmuch_db.run("dump") == before


def test_label_dry_run_limit_counts_messages(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out = run_cli(
        monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run", "--limit", "2"
    )
    assert code == 0
    full = GOLDEN_DRY_RUN.read_text().splitlines()
    assert out.splitlines() == full[:4]  # two messages, two lines each


def test_label_needs_lieer_maildir(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = yaml.safe_load(config_file.read_text())
    del data["pipeline"]["extract"]["lieer_maildir"]
    config_file.write_text(yaml.safe_dump(data))
    code, out, err = run_cli_err(
        monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run"
    )
    assert code == 2  # a config error: the run could not do its job
    assert out == ""
    assert "lieer_maildir" in err
    assert ollama.request_count == 0


def test_label_without_notmuch_exits_2(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PATH", "/nonexistent")
    code, out, err = run_cli_err(
        monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run"
    )
    assert code == 2
    assert out == ""
    assert "notmuch not found" in err
    assert ollama.request_count == 0


def test_label_errors_are_cli_errors() -> None:
    from email_labeler.config import ConfigError
    from email_labeler.errors import CLIError
    from email_labeler.label import TooManyFailures
    from email_labeler.notmuch_mail import NotmuchError

    for error in (ConfigError, NotmuchError, TooManyFailures):
        assert issubclass(error, CLIError)


def test_llm_failure_skips_that_message_and_exits_1(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.helpers.fake_llm import FakeReply

    ollama.script([FakeReply(status=500)])  # the newest message (bad_filename) fails
    code, out = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 1
    full = GOLDEN_DRY_RUN.read_text().splitlines()
    assert out.splitlines() == full[2:]


def test_unknown_action_is_a_config_error() -> None:
    from email_labeler.config import ConfigError
    from email_labeler.label import decision_for
    from email_labeler.pipeline.config import LoadConfig

    # LabelConfig rejects an unknown action at load (test_label_config.py);
    # decision_for still guards a load built in code.
    load = LoadConfig(category_actions={"main": ["apply_label", "teleport"]})
    with pytest.raises(ConfigError, match="teleport"):
        decision_for("x@y", "s", "main", "llm", load)


def test_label_writes_the_llm_logs_to_the_configs_paths(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The LLM logs go where --config's paths: block says, not to the paths
    config.py resolved at import from CONFIG_FILE (bead gmail-llm-labeler-cdj.7).

    The autouse isolate_llm_logs fixture points the import-time defaults at
    tmp_path; they must stay untouched.
    """
    from tests.helpers.fake_llm import FakeReply

    for key in ("LLM_LOG_FILE", "ERROR_LOG_FILE"):
        monkeypatch.delenv(key, raising=False)
    logs = tmp_path / "from-config"
    data = yaml.safe_load(config_file.read_text())
    data["paths"] = {
        "llm_log_file": str(logs / "llm.json"),
        "error_log_file": str(logs / "errors.log"),
    }
    config_file.write_text(yaml.safe_dump(data))
    ollama.script([FakeReply(status=500)])  # one failure, so the error log is written too

    code, _ = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 1

    assert (logs / "llm.json").read_text().strip()
    assert (logs / "errors.log").read_text().strip()
    # from-imported into llm_service, where isolate_llm_logs patches them
    assert not Path(getattr(llm_service_module, "LLM_LOG_FILE")).exists()  # noqa: B009
    assert not Path(getattr(llm_service_module, "ERROR_LOG_FILE")).exists()  # noqa: B009


def test_label_without_paths_logs_to_the_default_log_dir(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With no paths: block, the LLM logs go to the default log directory
    (~/.local/share/gmail-llm-labeler/logs, here redirected to tmp_path by the
    autouse isolate_llm_logs fixture). LLM_LOG_FILE and ERROR_LOG_FILE are not
    read (bead 9fs.10: the only env layer is ${VAR} in the file)."""
    from email_labeler import label as label_module
    from tests.helpers.fake_llm import FakeReply

    monkeypatch.setenv("LLM_LOG_FILE", str(tmp_path / "env" / "llm.json"))
    monkeypatch.setenv("ERROR_LOG_FILE", str(tmp_path / "env" / "errors.log"))
    assert "paths" not in yaml.safe_load(config_file.read_text())
    ollama.script([FakeReply(status=500)])

    code, _ = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 1

    # from-imported into label, where isolate_llm_logs patches it
    logs = Path(getattr(label_module, "get_default_log_dir")())  # noqa: B009
    assert str(logs).startswith(str(tmp_path))
    assert (logs / "llm_interactions.json").read_text().strip()
    assert (logs / "categorization_errors.log").read_text().strip()
    assert not (tmp_path / "env").exists()
