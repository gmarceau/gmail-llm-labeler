"""bin/gmail-llm-labeler, the command the scheduler runs: it only adds gmi's
and notmuch's directories to PATH and runs 'gmail-llm label' (test_cycle.py
covers the cycle itself).

Each test copies the script into a temp repo layout with a stub
venv/bin/gmail-llm that records its arguments and PATH. Nothing touches real
mail."""

import shutil
from pathlib import Path
from typing import Tuple

import pytest
from plumbum import local

SCRIPT = Path(__file__).resolve().parent.parent / "bin" / "gmail-llm-labeler"


def run_script(tmp: Path, *args: str, exit_code: int = 0) -> Tuple[int, str, str]:
    repo = tmp / "repo"
    (repo / "bin").mkdir(parents=True)
    shutil.copy(SCRIPT, repo / "bin" / SCRIPT.name)
    stub = repo / "venv" / "bin" / "gmail-llm"
    stub.parent.mkdir(parents=True)
    stub.write_text(f'#!/bin/sh\necho "$*"\necho "$PATH"\nexit {exit_code}\n')
    stub.chmod(0o755)
    home = tmp / "home"
    home.mkdir()
    with local.env(HOME=str(home), PATH="/usr/bin:/bin"):
        code, out, err = local[str(repo / "bin" / SCRIPT.name)][args].run(retcode=None)
    return code, out, err


def test_runs_label_with_gmi_and_notmuch_on_path(tmp_path: Path) -> None:
    code, out, _ = run_script(tmp_path)
    assert code == 0
    argv, path = out.splitlines()
    assert argv == "label"
    assert f"{tmp_path}/home/.local/bin" in path.split(":")
    assert "/opt/homebrew/bin" in path.split(":")


def test_passes_its_arguments_on(tmp_path: Path) -> None:
    _, out, _ = run_script(tmp_path, "--limit", "5", "-v")
    assert out.splitlines()[0] == "label --limit 5 -v"


@pytest.mark.parametrize("exit_code", [0, 1, 2])
def test_exits_with_labels_exit_code(tmp_path: Path, exit_code: int) -> None:
    code, _, _ = run_script(tmp_path, exit_code=exit_code)
    assert code == exit_code
