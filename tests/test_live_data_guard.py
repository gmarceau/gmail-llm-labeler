"""The suite must never touch the live data dir (~/.local/share/gmail-llm-labeler).

tests/conftest.py installs an audit hook that refuses to open any path under it. These tests show the hook catches the ways the code
reaches it by default. Each one clears the violation it caused, so the
conftest fixture that fails a test on any recorded violation lets it pass.
"""

from pathlib import Path
from typing import Iterator

import pytest

from email_labeler.config import get_default_data_dir, get_default_log_dir
from tests.helpers import live_data_guard
from tests.helpers.live_data_guard import LiveDataAccessError


@pytest.fixture
def expect_violation() -> Iterator[None]:
    yield
    assert live_data_guard.violations, "the guard recorded nothing"
    live_data_guard.violations.clear()


def test_opening_a_live_log_file_is_refused(expect_violation: None) -> None:
    with pytest.raises(LiveDataAccessError):
        open(get_default_log_dir() / "llm_interactions.json")


def test_opening_any_path_under_the_data_dir_is_refused(expect_violation: None) -> None:
    with pytest.raises(LiveDataAccessError):
        open(get_default_data_dir() / "never-created.txt", "w")


def test_paths_elsewhere_are_allowed(tmp_path: Path) -> None:
    (tmp_path / "x.txt").write_text("ok")
    assert not live_data_guard.violations
