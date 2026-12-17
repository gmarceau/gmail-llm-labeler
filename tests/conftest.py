"""Shared pytest fixtures for email labeler tests."""

import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List, Tuple
from unittest.mock import MagicMock, Mock, patch

import pytest

from email_labeler.database import EmailDatabase
from email_labeler.email_processor import EmailProcessor
from email_labeler.llm_service import LLMService
from email_labeler.pipeline.base import EmailRecord, EnrichedEmailRecord, PipelineContext
from email_labeler.pipeline.config import (
    EscalationConfig,
    ExtractConfig,
    LoadConfig,
    PipelineConfig,
    SyncConfig,
    TransformConfig,
)
from tests.helpers import live_data_guard

# Refuse, for the whole run, any open of a file under the live data dir
# (~/.local/share/gmail-llm-labeler): see tests/helpers/live_data_guard.py.
live_data_guard.install()


@pytest.fixture(autouse=True)
def no_live_data_access():
    """Fail a test that opened a live data file, even if the code under test
    caught the LiveDataAccessError and carried on."""
    live_data_guard.violations.clear()
    yield
    caught = list(live_data_guard.violations)
    live_data_guard.violations.clear()
    assert not caught, "test touched the live data dir:\n" + "\n".join(caught)


@pytest.fixture
def temp_database():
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
def database_with_data(temp_database):
    """Create a database with sample test data."""
    conn, db_file = temp_database
    db = EmailDatabase(conn=conn)

    # Add some test data
    test_emails = [
        (
            "email1",
            "Work Project",
            "john@company.com",
            datetime.now().isoformat(),
            "Meeting tomorrow",
        ),
        (
            "email2",
            "Newsletter",
            "news@newsletter.com",
            datetime.now().isoformat(),
            "Weekly updates",
        ),
        ("email3", "Personal", "friend@gmail.com", datetime.now().isoformat(), "Dinner plans"),
    ]

    for email_id, subject, sender, received_date, content in test_emails:
        db.save_email(email_id, subject, sender, received_date, content)
        db.update_email_labels(email_id, "Work", ["Label_1"])

    yield db
    conn.close()


@pytest.fixture
def mock_gmail_client():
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
def mock_openai_client():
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
def sample_email_records() -> List[EmailRecord]:
    """Create sample email records for testing."""
    return [
        EmailRecord(
            id="email1",
            subject="Weekly Team Meeting",
            sender="boss@company.com",
            content="Please join the weekly team meeting tomorrow at 2 PM.",
            received_date="2024-01-01T10:00:00Z",
        ),
        EmailRecord(
            id="email2",
            subject="Newsletter Subscription",
            sender="newsletter@example.com",
            content="Thank you for subscribing to our newsletter!",
            received_date="2024-01-01T11:00:00Z",
        ),
        EmailRecord(
            id="email3",
            subject="Lunch Plans",
            sender="friend@gmail.com",
            content="Want to grab lunch this Friday?",
            received_date="2024-01-01T12:00:00Z",
        ),
    ]


@pytest.fixture
def sample_enriched_email_records(sample_email_records) -> List[EnrichedEmailRecord]:
    """Create sample enriched email records for testing."""
    return [
        EnrichedEmailRecord(
            **sample_email_records[0].__dict__,
            category="Work",
            explanation="Business meeting notification",
            confidence=0.9,
            processing_time=1.5,
        ),
        EnrichedEmailRecord(
            **sample_email_records[1].__dict__,
            category="Newsletter",
            explanation="Subscription confirmation",
            confidence=0.8,
            processing_time=1.2,
        ),
        EnrichedEmailRecord(
            **sample_email_records[2].__dict__,
            category="Personal",
            explanation="Social invitation",
            confidence=0.85,
            processing_time=1.0,
        ),
    ]


@pytest.fixture
def pipeline_config():
    """Create a test pipeline configuration."""
    return PipelineConfig(
        extract=ExtractConfig(
            source="gmail", gmail_query="is:unread", batch_size=10, max_results=100
        ),
        transform=TransformConfig(
            llm_service="openai",
            model="gpt-3.5-turbo",
            max_content_length=4000,
            timeout=30,
            skip_on_error=True,
            categories=[
                "Marketing",
                "Response Needed / High Priority",
                "Bills",
                "Subscriptions",
                "Newsletters",
                "Personal",
                "Work",
                "Events",
                "Travel",
                "Receipts",
                "Low quality",
                "Notifications",
                "Other",
            ],
        ),
        load=LoadConfig(
            apply_labels=True,
            create_missing_labels=True,
            category_actions={
                "Marketing": ["apply_label", "archive"],
                "Response Needed / High Priority": ["apply_label", "star"],
                "Bills": ["apply_label", "star"],
                "Newsletters": ["apply_label", "archive"],
                "Low quality": ["apply_label", "archive", "mark_as_read"],
                "Notifications": ["apply_label", "mark_as_read"],
            },
            default_actions=["apply_label"],
        ),
        sync=SyncConfig(
            database_path="test_email_pipeline.db",
            save_metrics=True,
            track_history=True,
            batch_size=10,
            track_metrics=True,
        ),
    )


@pytest.fixture
def production_like_config():
    """Create a pipeline configuration in the production shape.

    Unlike the legacy ``pipeline_config`` fixture above (13 capitalized default
    categories, gpt-3.5-turbo), this mirrors what runs against the real mailbox:
    lowercase categories, freemail personal domains, no sender rules, header-only
    LLM input, and escalation at its defaults. Function-scoped, so every test
    gets its own instance and per-test overrides never leak between tests.
    """
    return PipelineConfig(
        transform=TransformConfig(
            categories=["transaction", "newsletter", "marketing", "cold-outreach", "main"],
            personal_domains=["gmail.com"],
            sender_rules={},
            llm_body_mode="none",
            # Spelled out for documentation: escalation stays at its default
            # (enabled=True, body_head_lines=10) in the production shape.
            escalation=EscalationConfig(),
        )
    )


@pytest.fixture
def pipeline_context(pipeline_config):
    """Create a test pipeline context."""
    return PipelineContext.create(
        config=pipeline_config, dry_run=False, preview_mode=False, test_mode=True
    )


@pytest.fixture
def pipeline_context_no_test_mode(pipeline_config):
    """Create a pipeline context without test mode for transform tests."""
    return PipelineContext.create(
        config=pipeline_config, dry_run=False, preview_mode=False, test_mode=False
    )


@pytest.fixture
def mock_metrics_tracker():
    """Create a mock metrics tracker."""
    tracker = MagicMock()
    tracker.calculate_metrics.return_value = {
        "emails_processed": 0,
        "emails_categorized": 0,
        "labels_applied": 0,
        "processing_time": 0.0,
    }
    tracker.add_test_result.return_value = None
    tracker.add_result.return_value = None
    return tracker


@pytest.fixture
def email_database(mock_sqlite_connection):
    """Create an EmailDatabase instance with mocked connection."""
    mock_conn, mock_cursor = mock_sqlite_connection
    return EmailDatabase(conn=mock_conn)


@pytest.fixture
def llm_service(mock_openai_client):
    """Create a mock LLMService instance."""

    mock_llm_service = MagicMock(spec=LLMService)

    # Configure common mock return values
    mock_llm_service.categorize_email.return_value = ("Work", "Business email")

    return mock_llm_service


@pytest.fixture
def real_llm_service(mock_openai_client, pipeline_config):
    """Create a real LLMService instance with mocked client."""

    return LLMService(
        categories=pipeline_config.transform.categories,
        max_content_length=pipeline_config.transform.max_content_length,
        llm_client=mock_openai_client,
        model="gpt-3.5-turbo",
    )


@pytest.fixture
def email_processor(mock_gmail_client):
    """Create a real EmailProcessor instance with mocked gmail client."""

    return EmailProcessor(gmail_client=mock_gmail_client)


@pytest.fixture
def mock_email_processor(mock_gmail_client):
    """Create a mock EmailProcessor instance for tests that need to mock methods."""

    mock_processor = MagicMock(spec=EmailProcessor)
    mock_processor.gmail = mock_gmail_client

    # Configure common mock return values
    mock_processor.get_or_create_label.return_value = "Label_1"
    mock_processor.add_labels_to_email.return_value = True
    mock_processor.remove_from_inbox.return_value = True
    mock_processor.fetch_emails_from_gmail.return_value = []

    return mock_processor


@pytest.fixture(autouse=True)
def mock_logging():
    """Mock logging to prevent log output during tests."""
    with (
        patch("logging.info"),
        patch("logging.error"),
        patch("logging.warning"),
        patch("logging.debug"),
    ):
        yield


@pytest.fixture(autouse=True)
def isolate_llm_logs(tmp_path, monkeypatch):
    """Redirect LLMService's log files to tmp_path so no test can write to the
    production logs (~/.local/share/gmail-llm-labeler/logs/).

    llm_service.py from-imports LLM_LOG_FILE/ERROR_LOG_FILE from config, so
    the production paths are copied into email_labeler.llm_service's own
    namespace at import time — patching email_labeler.config has no effect on
    _log_interaction/_log_error. Autouse: every test that constructs a real
    LLMService (mocked client, real categorize_email) is redirected, no opt-out.
    """
    monkeypatch.setattr(
        "email_labeler.llm_service.LLM_LOG_FILE", str(tmp_path / "llm_interactions.json")
    )
    monkeypatch.setattr(
        "email_labeler.llm_service.ERROR_LOG_FILE", str(tmp_path / "categorization_errors.log")
    )
    # 'label' resolves a log its config leaves unset in the default log dir
    # (from-imported, so patched in label's namespace).
    monkeypatch.setattr("email_labeler.label.get_default_log_dir", lambda: tmp_path / "default-logs")


@pytest.fixture
def cli_args():
    """Create sample CLI arguments for testing."""
    return type(
        "Args",
        (),
        {
            "test": False,
            "preview": False,
            "limit": None,
            "output": None,
            "use_gmail": False,
            "query": "is:unread",
        },
    )()


# Utility fixtures for common mock patterns


@pytest.fixture
def mock_file_operations():
    """Mock file operations."""
    with (
        patch("builtins.open", create=True) as mock_open,
        patch("os.path.exists", return_value=True),
        patch("json.dump"),
        patch("json.load", return_value={}),
    ):
        yield mock_open


@pytest.fixture
def mock_datetime():
    """Mock datetime for consistent testing."""
    with patch("email_labeler.database.datetime") as mock_dt:
        mock_now = Mock()
        mock_now.isoformat.return_value = "2024-01-01T12:00:00"
        mock_dt.now.return_value = mock_now
        yield mock_dt


# Parametrized fixtures for different test scenarios


@pytest.fixture(params=[True, False])
def test_mode(request):
    """Parametrize tests for both test and normal modes."""
    return request.param


@pytest.fixture(params=["OpenAI", "Ollama"])
def llm_service_type(request):
    """Parametrize tests for different LLM services."""
    return request.param


@pytest.fixture(params=[1, 5, 10])
def batch_size(request):
    """Parametrize tests for different batch sizes."""
    return request.param


# ---------------------------------------------------------------------------
# Harness for the notmuch rewrite (epic gmail-llm-labeler-9fs, testing strategy).
# Helpers live in tests/helpers/; these are the fixtures that use them.
# ---------------------------------------------------------------------------

from tests.helpers import DUMMY_KEY  # noqa: E402
from tests.helpers import network_guard  # noqa: E402
from tests.helpers.corpus import build_notmuch_corpus, notmuch_binary  # noqa: E402
from tests.helpers.fake_llm import FakeLLMServer  # noqa: E402


def pytest_collection_modifyitems(config, items):
    """Skip tests marked 'notmuch' when the notmuch binary is not installed."""
    if notmuch_binary() is not None:
        return
    skip = pytest.mark.skip(reason="notmuch binary not found")
    for item in items:
        if "notmuch" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def block_network(request, monkeypatch):
    """No test reaches the network: only localhost and Unix sockets connect.

    Tests marked 'live' (run only when the user asks) are exempt.
    """
    if request.node.get_closest_marker("live") is None:
        network_guard.install(monkeypatch)
    yield


@pytest.fixture
def notmuch_db(tmp_path, monkeypatch):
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
def fake_llm():
    """A fake ollama / OpenAI-compatible server on 127.0.0.1 (tests/helpers/fake_llm.py)."""
    server = FakeLLMServer().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def dummy_key_file(tmp_path):
    """A made-up API key in a 0600 file under tmp_path; the content is DUMMY_KEY."""
    path = tmp_path / "openrouter.key"
    path.write_text(DUMMY_KEY + "\n")
    path.chmod(0o600)
    return path


# ------------------------------------------------ 'label' on the throwaway database


@pytest.fixture
def config_file(tmp_path):
    """The golden config as 'label' reads it: the old pipeline's settings minus
    the keys 'label' removed, plus where lieer's Maildir is in the throwaway
    database."""
    import yaml

    from tests.helpers.corpus import LIEER_ACCOUNT
    from tests.test_golden_decisions import CONFIG_FILE

    data = yaml.safe_load(CONFIG_FILE.read_text())
    data["pipeline"]["extract"] = {"lieer_maildir": f"{LIEER_ACCOUNT}/mail"}
    del data["pipeline"]["transform"]["skip_on_error"]
    del data["pipeline"]["load"]["apply_labels"]
    del data["pipeline"]["load"]["create_missing_labels"]
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.fixture
def ollama(fake_llm, monkeypatch):
    """fake_llm scripted with the golden answers, as the ollama the LLM service calls."""
    import email_labeler.ollama_backend as ollama_backend_module
    from tests.test_golden_decisions import _stub_llm

    monkeypatch.setattr(ollama_backend_module, "OLLAMA_BASE_URL", fake_llm.ollama_base_url)
    _stub_llm(fake_llm)
    return fake_llm
