"""The suite must never touch the live data dir (~/.local/share/gmail-llm-labeler).

tests/conftest.py installs an audit hook that refuses to open, or sqlite-connect
to, any path under it. These tests show the hook catches the ways the code
reaches it by default. Each one clears the violation it caused, so the
conftest fixture that fails a test on any recorded violation lets it pass.
"""

import sqlite3
from pathlib import Path
from typing import Iterator

import pytest

from email_labeler.config import get_default_data_dir, get_default_log_dir
from email_labeler.database import DATABASE_FILE, EmailDatabase
from tests.helpers import live_data_guard
from tests.helpers.live_data_guard import LiveDataAccessError


@pytest.fixture
def expect_violation() -> Iterator[None]:
    yield
    assert live_data_guard.violations, "the guard recorded nothing"
    live_data_guard.violations.clear()


def test_email_database_on_its_default_path_is_refused(expect_violation: None) -> None:
    with pytest.raises(LiveDataAccessError):
        EmailDatabase()


def test_sqlite_connect_to_the_live_database_is_refused(expect_violation: None) -> None:
    with pytest.raises(LiveDataAccessError):
        sqlite3.connect(DATABASE_FILE)


def test_opening_a_live_log_file_is_refused(expect_violation: None) -> None:
    with pytest.raises(LiveDataAccessError):
        open(get_default_log_dir() / "llm_interactions.json")


def test_opening_any_path_under_the_data_dir_is_refused(expect_violation: None) -> None:
    with pytest.raises(LiveDataAccessError):
        open(get_default_data_dir() / "never-created.txt", "w")


def test_paths_elsewhere_are_allowed(tmp_path: Path) -> None:
    database = EmailDatabase(database_file=str(tmp_path / "test.db"))
    database.conn.close()
    (tmp_path / "x.txt").write_text("ok")
    sqlite3.connect(":memory:").close()
    assert not live_data_guard.violations
