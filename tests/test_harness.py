"""Tests of the test harness itself: the throwaway notmuch database, the fake
LLM server, the network guard and the dummy key file.

If these fail, every test built on the harness is suspect, so they run first
in a failing build's output (alphabetical order puts them early enough).
"""

import json
import socket
from pathlib import Path

import httpx
import pytest
from plumbum import local

from tests.helpers.corpus import CORPUS, LIEER_ACCOUNT, NotmuchCorpus
from tests.helpers.fake_llm import FakeLLMServer, FakeReply
from tests.helpers.network_guard import NetworkBlockedError

# ---------------------------------------------------------------- notmuch


def _search_files(notmuch_db: NotmuchCorpus, query: str) -> list[Path]:
    out = notmuch_db.run("search", "--output=files", query)
    return sorted(Path(line) for line in out.splitlines() if line)


@pytest.mark.notmuch
def test_notmuch_db_lives_under_tmp_path(notmuch_db: NotmuchCorpus, tmp_path: Path) -> None:
    configured = Path(notmuch_db.run("config", "get", "database.path").strip())
    assert configured.resolve().is_relative_to(tmp_path.resolve())
    assert notmuch_db.root.resolve().is_relative_to(tmp_path.resolve())
    assert (notmuch_db.root / ".notmuch").is_dir()


@pytest.mark.notmuch
def test_code_under_test_sees_the_throwaway_config(notmuch_db: NotmuchCorpus) -> None:
    """The code runs notmuch through plumbum, whose local.env is a copy of the
    environment: the fixture must point that copy at the throwaway database too."""
    assert local.env["NOTMUCH_CONFIG"] == str(notmuch_db.config_path)
    assert "NOTMUCH_DATABASE" not in local.env and "NOTMUCH_PROFILE" not in local.env


@pytest.mark.notmuch
def test_notmuch_finds_every_corpus_message(notmuch_db: NotmuchCorpus) -> None:
    out = notmuch_db.run("search", "--output=messages", "*")
    ids = {line.removeprefix("id:") for line in out.splitlines() if line}
    assert ids == {m.message_id for m in CORPUS.values()}


@pytest.mark.notmuch
def test_lieer_path_scope_excludes_the_other_maildir(notmuch_db: NotmuchCorpus) -> None:
    out = notmuch_db.run(
        "search", "--output=messages", f"path:{LIEER_ACCOUNT}/mail/**"
    )
    ids = {line.removeprefix("id:") for line in out.splitlines() if line}
    assert CORPUS["outside_lieer"].message_id not in ids
    assert CORPUS["personal"].message_id in ids
    # The two-file message has one copy inside lieer's Maildir, so it is in.
    assert CORPUS["two_files"].message_id in ids


@pytest.mark.notmuch
def test_two_files_message_has_one_file_in_each_maildir(notmuch_db: NotmuchCorpus) -> None:
    files = _search_files(notmuch_db, f"id:{CORPUS['two_files'].message_id}")
    assert len(files) == 2
    assert {f.parent.parent for f in files} == {notmuch_db.lieer_maildir, notmuch_db.other_maildir}


@pytest.mark.notmuch
def test_lieer_filenames_carry_the_gmail_id_except_the_bad_one(notmuch_db: NotmuchCorpus) -> None:
    for key, msg in CORPUS.items():
        files = _search_files(notmuch_db, f"id:{msg.message_id}")
        lieer_files = [f for f in files if f.is_relative_to(notmuch_db.lieer_maildir)]
        if key == "bad_filename":
            assert lieer_files and ":2," not in lieer_files[0].name
        elif key == "outside_lieer":
            assert lieer_files == []
        else:
            assert [f.name.split(":2,")[0] for f in lieer_files] == [msg.gmail_id]


@pytest.mark.notmuch
def test_already_categorized_message_carries_its_category_tag(notmuch_db: NotmuchCorpus) -> None:
    msg = CORPUS["already_categorized"]
    out = notmuch_db.run("search", "--output=tags", f"id:{msg.message_id}")
    assert set(out.split()) >= {"inbox", "newsletter"}


@pytest.mark.notmuch
def test_notmuch_db_messages_resolve_through_the_fixture(notmuch_db: NotmuchCorpus) -> None:
    assert notmuch_db.message_files("personal") == [
        notmuch_db.lieer_maildir / "cur" / f"{CORPUS['personal'].gmail_id}:2,"
    ]


# ---------------------------------------------------------------- fake LLM


def test_fake_llm_answers_ollama_chat_in_script_order(fake_llm: FakeLLMServer) -> None:
    fake_llm.script(["main", "newsletter"])
    answers = []
    for _ in range(2):
        r = httpx.post(f"{fake_llm.url}/api/chat", json={"model": "m", "messages": []})
        r.raise_for_status()
        answers.append(json.loads(r.json()["message"]["content"])["category"])
    assert answers == ["main", "newsletter"]
    assert fake_llm.request_count == 2
    assert fake_llm.requests[0]["path"] == "/api/chat"
    assert fake_llm.requests[0]["json"] == {"model": "m", "messages": []}


def test_fake_llm_answers_openai_chat_completions(fake_llm: FakeLLMServer) -> None:
    fake_llm.script(["marketing"])
    r = httpx.post(f"{fake_llm.url}/v1/chat/completions", json={"model": "m", "messages": []})
    r.raise_for_status()
    content = r.json()["choices"][0]["message"]["content"]
    assert json.loads(content)["category"] == "marketing"
    assert fake_llm.request_count == 1


def test_fake_llm_answer_by_request(fake_llm: FakeLLMServer) -> None:
    fake_llm.answer_by(lambda req: "transaction" if "receipt" in json.dumps(req) else "main")
    r = httpx.post(f"{fake_llm.url}/api/chat", json={"messages": [{"content": "your receipt"}]})
    assert json.loads(r.json()["message"]["content"])["category"] == "transaction"


def test_fake_llm_raw_and_error_replies(fake_llm: FakeLLMServer) -> None:
    fake_llm.script([FakeReply(content="not json"), FakeReply(status=500)])
    r = httpx.post(f"{fake_llm.url}/api/chat", json={})
    assert r.json()["message"]["content"] == "not json"
    r = httpx.post(f"{fake_llm.url}/api/chat", json={})
    assert r.status_code == 500


def test_fake_llm_delay_triggers_client_timeout(fake_llm: FakeLLMServer) -> None:
    fake_llm.script([FakeReply(content="{}", delay=1.0)])
    with pytest.raises(httpx.TimeoutException):
        httpx.post(f"{fake_llm.url}/api/chat", json={}, timeout=0.2)


def test_fake_llm_unscripted_request_fails_loudly(fake_llm: FakeLLMServer) -> None:
    r = httpx.post(f"{fake_llm.url}/api/chat", json={})
    assert r.status_code == 500
    assert fake_llm.unscripted == 1


def test_fake_llm_health_check_is_not_counted(fake_llm: FakeLLMServer) -> None:
    assert httpx.get(fake_llm.url).status_code == 200
    assert fake_llm.request_count == 0


def test_real_llm_service_talks_to_fake_ollama(fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch) -> None:
    """The ollama path works against the fake server unchanged."""
    from email_labeler import ollama_backend
    from email_labeler.llm_service import LLMService

    monkeypatch.setattr(ollama_backend, "OLLAMA_BASE_URL", fake_llm.ollama_base_url)
    fake_llm.script(["newsletter"])
    svc = LLMService(categories=["main", "newsletter"], service="ollama", model="m", timeout=5)
    category, _ = svc.categorize_email("Subject: weekly digest\n\nhello")
    assert category == "newsletter"
    assert fake_llm.request_count == 1
    body = fake_llm.requests[0]["json"]
    assert body["format"]["properties"]["category"]["enum"] == ["main", "newsletter"]
    assert body["options"]["num_ctx"] == 2048


# ---------------------------------------------------------------- network guard


def test_guard_refuses_non_localhost_connection() -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(NetworkBlockedError):
            s.connect(("93.184.216.34", 80))
        assert s.connect_ex(("93.184.216.34", 80)) != 0
    finally:
        s.close()


def test_guard_refuses_dns_lookup_of_remote_host() -> None:
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("example.com", 443)


def test_guard_refuses_http_client_to_remote_host() -> None:
    with pytest.raises((NetworkBlockedError, httpx.ConnectError)):
        httpx.get("https://openrouter.ai/api/v1/models", timeout=2)


def test_guard_allows_localhost(fake_llm: FakeLLMServer) -> None:
    assert httpx.get(fake_llm.url.replace("127.0.0.1", "localhost")).status_code == 200


def test_guard_does_not_block_subprocesses() -> None:
    """The guard is in-process only; it must not break running a command."""
    assert local["true"].run(retcode=None)[0] == 0


# ---------------------------------------------------------------- dummy key


def test_dummy_key_file(dummy_key_file: Path, tmp_path: Path) -> None:
    from tests.helpers import DUMMY_KEY

    assert dummy_key_file.is_relative_to(tmp_path)
    assert dummy_key_file.read_text().strip() == DUMMY_KEY
    assert dummy_key_file.stat().st_mode & 0o077 == 0
