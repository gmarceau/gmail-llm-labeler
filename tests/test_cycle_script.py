"""bin/gmail-llm-labeler, the scheduled cycle: gmi sync, gmail-llm label, gmi push.

Each test copies the script into a temp repo layout, with stub gmi, notmuch and
venv/bin/gmail-llm that record their calls. Nothing touches real mail."""

import shutil
from pathlib import Path
from typing import List, Tuple

import pytest
from plumbum import local

SCRIPT = Path(__file__).resolve().parent.parent / "bin" / "gmail-llm-labeler"


def _stub(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\necho "$(basename "$0") $*" >> "$CALLS"\n{body}\n')
    path.chmod(0o755)


class Cycle:
    def __init__(self, tmp: Path, label_exit: int = 0, sync_exit: int = 0) -> None:
        self.tmp = tmp
        self.repo = tmp / "repo"
        (self.repo / "bin").mkdir(parents=True)
        shutil.copy(SCRIPT, self.repo / "bin" / SCRIPT.name)
        (self.repo / "config").mkdir()
        (self.repo / "config" / "default.yml").write_text(
            "pipeline:\n  extract:\n    lieer_maildir: me.gmail/mail\n"
        )
        (self.repo / "config" / "local.yml").write_text(
            "pipeline:\n  extract:\n    lieer_maildir: acct.gmail/mail\n"
        )
        self.mail_root = tmp / "mail"
        self.mail_root.mkdir()
        _stub(
            self.repo / "venv" / "bin" / "gmail-llm",
            f"exit {label_exit}",
        )
        stubs = tmp / "stubs"
        _stub(
            stubs / "gmi",
            f'case "$1" in sync) exit {sync_exit};; esac',
        )
        _stub(stubs / "notmuch", f'echo "{self.mail_root}"')
        self.stubs = stubs
        self.calls = tmp / "calls.txt"
        self.tmpdir = tmp / "t"
        self.tmpdir.mkdir()

    def run(self) -> Tuple[int, str, str]:
        with local.env(
            PATH=f"{self.stubs}:{local.env['PATH']}",
            CALLS=str(self.calls),
            TMPDIR=str(self.tmpdir),
        ):
            code, out, err = local[str(self.repo / "bin" / SCRIPT.name)].run(
                retcode=None
            )
        return code, out, err

    def recorded(self) -> List[str]:
        if not self.calls.exists():
            return []
        return [
            line
            for line in self.calls.read_text().splitlines()
            if not line.startswith("notmuch ")
        ]


def test_runs_sync_label_push_in_order(tmp_path: Path) -> None:
    cycle = Cycle(tmp_path)
    code, out, _ = cycle.run()
    gmi_dir = cycle.mail_root / "acct.gmail"
    assert code == 0
    assert cycle.recorded() == [
        f"gmi sync -C {gmi_dir}",
        "gmail-llm label",
        f"gmi push -C {gmi_dir}",
    ]
    assert "== gmi sync ==" in out


def test_failed_sync_stops_and_names_the_step(tmp_path: Path) -> None:
    cycle = Cycle(tmp_path, sync_exit=3)
    code, _, err = cycle.run()
    assert code != 0
    assert [c.split()[0] for c in cycle.recorded()] == ["gmi"]
    assert "FAILED: gmi sync" in err


def test_label_exit_1_still_pushes_then_exits_1(tmp_path: Path) -> None:
    cycle = Cycle(tmp_path, label_exit=1)
    code, _, err = cycle.run()
    assert code == 1
    assert cycle.recorded()[-1].startswith("gmi push")
    assert "FAILED: gmail-llm label" in err


def test_label_exit_2_stops_before_push(tmp_path: Path) -> None:
    cycle = Cycle(tmp_path, label_exit=2)
    code, _, err = cycle.run()
    assert code == 2
    assert not any(c.startswith("gmi push") for c in cycle.recorded())
    assert "FAILED: gmail-llm label" in err


def test_held_lock_exits_0_without_running_anything(tmp_path: Path) -> None:
    cycle = Cycle(tmp_path)
    lock = cycle.tmpdir / "gmail-llm-labeler.lock"
    lock.mkdir()
    code, _, _ = cycle.run()
    assert code == 0
    assert cycle.recorded() == []
    assert lock.exists()


@pytest.mark.parametrize("label_exit", [0, 2])
def test_lock_is_released_after_a_run(tmp_path: Path, label_exit: int) -> None:
    cycle = Cycle(tmp_path, label_exit=label_exit)
    cycle.run()
    assert not (cycle.tmpdir / "gmail-llm-labeler.lock").exists()
