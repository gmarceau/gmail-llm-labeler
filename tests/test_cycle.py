"""'label' without --dry-run is the whole cycle: take the lock, gmi sync,
classify and tag, gmi push (email_labeler/cycle.py, cli.Label.main).

gmi is the stub from the conftest (tests/helpers/fake_gmi.py). The
classifying is stubbed here; test_label_apply.py runs it for real."""

import os
import subprocess
from pathlib import Path
from typing import Any, List

import pytest
from plumbum import local

from email_labeler import cycle
from email_labeler import label as label_module
from email_labeler.cycle import state_dir as real_state_dir
from email_labeler.errors import CLIError
from tests.helpers.corpus import LIEER_ACCOUNT, NotmuchCorpus
from tests.helpers.env import set_local_env, setenv
from tests.helpers.fake_gmi import FakeGmi
from tests.test_label_dry_run import run_cli_err

pytestmark = pytest.mark.notmuch


class Steps:
    """What ran, in order: 'gmi sync', 'label', 'gmi push'."""

    def __init__(self, gmi: FakeGmi) -> None:
        self.gmi = gmi
        self.labels: List[int] = []  # the gmi call count when label ran
        self.failures = 0  # what the stubbed classifying returns
        self.error: CLIError | None = None  # or what it raises

    def order(self) -> List[str]:
        names = [f"gmi {c}" for c in self.gmi.commands()]
        for at in reversed(self.labels):
            names.insert(at, "label")
        return names


@pytest.fixture
def steps(fake_gmi: FakeGmi, monkeypatch: pytest.MonkeyPatch) -> Steps:
    """Stub the classifying: it returns the number in steps.failures, or raises
    steps.error."""
    rec = Steps(fake_gmi)

    def run(*args: Any, **kwargs: Any) -> int:
        rec.labels.append(len(fake_gmi.calls()))
        if rec.error is not None:
            raise rec.error
        return rec.failures

    monkeypatch.setattr(label_module, "run", run)
    return rec


def label(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Path,
          *args: str) -> Any:
    return run_cli_err(monkeypatch, capsys, "label", "--config", str(config), *args)


def hold_lock(pid: int) -> Path:
    lock = Path(str(cycle.lock_path()))
    lock.mkdir(parents=True)
    (lock / "pid").write_text(f"{pid}\n")
    return lock


def dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


# ------------------------------------------------------------ the steps


def test_runs_gmi_sync_label_gmi_push_on_lieers_repo(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    code, _, _ = label(monkeypatch, capsys, config_file)
    assert code == 0
    assert steps.order() == ["gmi sync", "label", "gmi push"]
    repo = notmuch_db.root / LIEER_ACCOUNT
    assert steps.gmi.calls() == [f"sync -C {repo}", f"push -C {repo}"]


def test_dry_run_runs_no_gmi_and_ignores_the_lock(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    hold_lock(os.getpid())
    code, _, _ = label(monkeypatch, capsys, config_file, "--dry-run")
    assert code == 0
    assert steps.order() == ["label"]


def test_failed_sync_stops_before_label_and_exits_2(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    steps.gmi.fail("sync", 3)
    code, _, err = label(monkeypatch, capsys, config_file)
    assert code == 2
    assert steps.order() == ["gmi sync"]
    assert "gmi sync failed (exit 3)" in err
    assert not cycle.lock_path().exists()


def test_failed_push_exits_2(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    steps.gmi.fail("push", 1)
    code, _, err = label(monkeypatch, capsys, config_file)
    assert code == 2
    assert "gmi push failed (exit 1)" in err


def test_missing_gmi_exits_2_before_label(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    notmuch_dir = Path(notmuch_db.binary).parent
    set_local_env(monkeypatch, "PATH", str(notmuch_dir))
    if (notmuch_dir / "gmi").exists():
        pytest.skip("gmi installed next to notmuch")
    code, _, err = label(monkeypatch, capsys, config_file)
    assert code == 2
    assert "gmi not found" in err
    assert steps.labels == []


def test_unclassified_messages_still_push_then_exit_1(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    steps.failures = 2
    code, _, _ = label(monkeypatch, capsys, config_file)
    assert code == 1
    assert steps.order() == ["gmi sync", "label", "gmi push"]


def test_a_label_error_stops_before_push_and_exits_2(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    steps.error = CLIError("too many failures in a row")
    code, _, err = label(monkeypatch, capsys, config_file)
    assert code == 2
    assert steps.order() == ["gmi sync", "label"]
    assert "too many failures in a row" in err
    assert not cycle.lock_path().exists()


# ------------------------------------------------------------ the lock


def test_held_lock_exits_0_without_running_anything(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    lock = hold_lock(os.getpid())
    code, _, err = label(monkeypatch, capsys, config_file)
    assert code == 0
    assert steps.order() == []
    assert "another run holds" in err
    assert (lock / "pid").read_text() == f"{os.getpid()}\n"


def test_lock_being_taken_without_a_pid_yet_counts_as_held(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    Path(str(cycle.lock_path())).mkdir(parents=True)
    code, _, _ = label(monkeypatch, capsys, config_file)
    assert code == 0
    assert steps.order() == []


def test_lock_of_a_gone_run_is_taken_over(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    hold_lock(dead_pid())
    code, _, _ = label(monkeypatch, capsys, config_file)
    assert code == 0
    assert steps.order() == ["gmi sync", "label", "gmi push"]
    assert not cycle.lock_path().exists()


def test_lock_is_held_during_the_run_and_released_after(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    seen: List[str] = []

    def run(*args: Any, **kwargs: Any) -> int:
        seen.append(Path(str(cycle.lock_path() / "pid")).read_text())
        return 0

    monkeypatch.setattr(label_module, "run", run)
    code, _, _ = label(monkeypatch, capsys, config_file)
    assert code == 0
    assert seen == [f"{os.getpid()}\n"]
    assert not cycle.lock_path().exists()


@pytest.mark.parametrize("tmpdir", ["from-shortcuts", "from-a-terminal"])
def test_the_lock_is_under_home_whatever_the_tmpdir(
    notmuch_db: NotmuchCorpus, config_file: Path, steps: Steps, tmp_path: Path, tmpdir: str,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Shortcuts and a terminal give a run different TMPDIRs: both see one lock."""
    home = tmp_path / "home"
    home.mkdir()
    set_local_env(monkeypatch, "HOME", str(home))
    (tmp_path / tmpdir).mkdir()
    setenv(monkeypatch, "TMPDIR", str(tmp_path / tmpdir))
    monkeypatch.setattr(cycle, "state_dir", real_state_dir)
    assert cycle.lock_path() == local.path(str(home)) / ".local/state/gmail-llm-labeler/cycle.lock"

    hold_lock(os.getpid())
    code, _, _ = label(monkeypatch, capsys, config_file)
    assert code == 0
    assert steps.order() == []
