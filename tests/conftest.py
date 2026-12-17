"""Shared pytest fixtures for email labeler tests."""

import sqlite3
import tempfile
from pathlib import Path
from typing import Iterator, List, Tuple
from unittest.mock import MagicMock, Mock, patch

import pytest

from email_labeler.database import EmailDatabase
from email_labeler.llm_service import LLMService
from tests.helpers import DUMMY_KEY, live_data_guard, network_guard
from tests.helpers.corpus import NotmuchCorpus, build_notmuch_corpus, notmuch_binary
from tests.helpers.fake_llm import FakeLLMServer

# Refuse, for the whole run, any open of a file under the live data dir
# (~/.local/share/gmail-llm-labeler): see tests/helpers/live_data_guard.py.
live_data_guard.install()


@pytest.fixture(autouse=True)
def no_live_data_access() -> Iterator[None]:
    """Fail a test that opened a live data file, even if the code under test
    caught the LiveDataAccessError and carried on."""
    live_data_guard.violations.clear()
    yield
    caught = list(live_data_guard.violations)
    live_data_guard.violations.clear()
    assert not caught, "test touched the live data dir:\n" + "\n".join(caught)


@pytest.fixture
def temp_database() -> Iterator[Tuple[sqlite3.Connection, str]]:
    """Create a temporary SQLite database for testing."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        conn = sqlite3.connect(tmp.name)
        yield conn, tmp.name
        conn.close()


@pytest.fixture
def mock_sqlite_connection() -> Tuple[MagicMock, MagicMock]:
    """Create a mock SQLite connection."""
    mock_conn = MagicMock(spec=sqlite3.Connection)
    mock_cursor = MagicMock(spec=sqlite3.Cursor)
    mock_conn.cursor.return_value = mock_cursor
    mock_cursor.fetchone.return_value = None
    mock_cursor.fetchall.return_value = []
    return mock_conn, mock_cursor


@pytest.fixture
def mock_gmail_client() -> MagicMock:
    """Create a mock Gmail API client."""
    mock_client = MagicMock()

    # Mock the users().messages() chain
    mock_messages = MagicMock()
    mock_client.users.return_value.messages.return_value = mock_messages

    # Mock list response
    mock_messages.list.return_value.execute.return_value = {
        "messages": [
            {"id": "msg1", "threadId": "thread1"},
            {"id": "msg2", "threadId": "thread2"},
        ]
    }

    # Mock get response
    mock_messages.get.return_value.execute.return_value = {
        "id": "msg1",
        "payload": {
            "headers": [
                {"name": "Subject", "value": "Test Subject"},
                {"name": "From", "value": "test@example.com"},
                {"name": "Date", "value": "Mon, 01 Jan 2024 12:00:00 +0000"},
            ],
            "body": {"data": "VGVzdCBjb250ZW50"},  # base64 encoded "Test content"
        },
    }

    # Mock modify response
    mock_messages.modify.return_value.execute.return_value = {}

    # Mock labels
    mock_labels = MagicMock()
    mock_client.users.return_value.labels.return_value = mock_labels
    mock_labels.list.return_value.execute.return_value = {
        "labels": [
            {"id": "Label_1", "name": "Work", "type": "user"},
            {"id": "Label_2", "name": "Personal", "type": "user"},
        ]
    }
    mock_labels.create.return_value.execute.return_value = {"id": "Label_3", "name": "NewLabel"}

    return mock_client


@pytest.fixture
def mock_openai_client() -> MagicMock:
    """Create a mock OpenAI client."""
    mock_client = MagicMock()

    # Mock chat completion response
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = (
        '{"category": "Work", "explanation": "Business related email"}'
    )

    mock_client.chat.completions.create.return_value = mock_response

    return mock_client


@pytest.fixture
def email_database(mock_sqlite_connection: Tuple[MagicMock, MagicMock]) -> EmailDatabase:
    """Create an EmailDatabase instance with mocked connection."""
    mock_conn, mock_cursor = mock_sqlite_connection
    return EmailDatabase(conn=mock_conn)


@pytest.fixture
def real_llm_service(mock_openai_client: MagicMock) -> LLMService:
    """Create a real LLMService instance with mocked client."""

    return LLMService(
        categories=["Marketing", "Work", "Personal", "Bills", "Newsletters", "Other"],
        max_content_length=4000,
        llm_client=mock_openai_client,
        model="gpt-3.5-turbo",
    )


@pytest.fixture(autouse=True)
def mock_logging() -> Iterator[None]:
    """Mock logging to prevent log output during tests."""
    with (
        patch("logging.info"),
        patch("logging.error"),
        patch("logging.warning"),
        patch("logging.debug"),
    ):
        yield


@pytest.fixture(autouse=True)
def isolate_llm_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the LLM logs out of the production log dir
    (~/.local/share/gmail-llm-labeler/logs/): 'label' and llm-log resolve a log
    the config leaves unset in the default log dir, from-imported into label's
    namespace, so it is patched there. Autouse, no opt-out.
    """
    monkeypatch.setattr("email_labeler.label.get_default_log_dir", lambda: tmp_path / "default-logs")


@pytest.fixture
def mock_datetime() -> Iterator[MagicMock]:
    """Mock datetime for consistent testing."""
    with patch("email_labeler.database.datetime") as mock_dt:
        mock_now = Mock()
        mock_now.isoformat.return_value = "2024-01-01T12:00:00"
        mock_dt.now.return_value = mock_now
        yield mock_dt


# ---------------------------------------------------------------------------
# Harness for the notmuch rewrite (epic gmail-llm-labeler-9fs, testing strategy).
# Helpers live in tests/helpers/; these are the fixtures that use them.
# ---------------------------------------------------------------------------

def pytest_collection_modifyitems(config: pytest.Config, items: List[pytest.Item]) -> None:
    """Skip tests marked 'notmuch' when the notmuch binary is not installed."""
    if notmuch_binary() is not None:
        return
    skip = pytest.mark.skip(reason="notmuch binary not found")
    for item in items:
        if "notmuch" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def block_network(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """No test reaches the network: only localhost and Unix sockets connect.

    Tests marked 'live' (run only when the user asks) are exempt.
    """
    if request.node.get_closest_marker("live") is None:
        network_guard.install(monkeypatch)
    yield


@pytest.fixture
def notmuch_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NotmuchCorpus:
    """A throwaway notmuch database of the synthetic corpus (tests/helpers/corpus.py).

    NOTMUCH_CONFIG points at its config in tmp_path for the whole test, so
    code under test that shells out to notmuch sees this database and never
    the real one.
    """
    binary = notmuch_binary()
    if binary is None:
        pytest.skip("notmuch binary not found")
    db = build_notmuch_corpus(tmp_path, binary)
    monkeypatch.setenv("NOTMUCH_CONFIG", str(db.config_path))
    monkeypatch.delenv("NOTMUCH_DATABASE", raising=False)
    monkeypatch.delenv("NOTMUCH_PROFILE", raising=False)
    # Belt and braces: the database notmuch actually opens is ours.
    configured = Path(db.run("config", "get", "database.path").strip()).resolve()
    assert configured.is_relative_to(tmp_path.resolve()), configured
    return db


@pytest.fixture
def fake_llm() -> Iterator[FakeLLMServer]:
    """A fake ollama / OpenAI-compatible server on 127.0.0.1 (tests/helpers/fake_llm.py)."""
    server = FakeLLMServer().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def dummy_key_file(tmp_path: Path) -> Path:
    """A made-up API key in a 0600 file under tmp_path; the content is DUMMY_KEY."""
    path = tmp_path / "openrouter.key"
    path.write_text(DUMMY_KEY + "\n")
    path.chmod(0o600)
    return path


# ------------------------------------------------ 'label' on the throwaway database


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    """The golden config (tests/golden/label_config.yaml), plus where lieer's
    Maildir is in the throwaway database."""
    import yaml

    from tests.helpers.corpus import LIEER_ACCOUNT
    from tests.helpers.golden import CONFIG_FILE

    data = yaml.safe_load(CONFIG_FILE.read_text())
    data["pipeline"]["extract"] = {"lieer_maildir": f"{LIEER_ACCOUNT}/mail"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture
def ollama(fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch) -> FakeLLMServer:
    """fake_llm scripted with the golden answers, as the ollama the LLM service calls."""
    import email_labeler.ollama_backend as ollama_backend_module
    from tests.helpers.golden import stub_llm

    monkeypatch.setattr(ollama_backend_module, "OLLAMA_BASE_URL", fake_llm.ollama_base_url)
    stub_llm(fake_llm)
    return fake_llm
