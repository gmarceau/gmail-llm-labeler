"""'label' writes the tags (bead gmail-llm-labeler-9fs.4.1, slice 2a).

notmuch_mail.apply feeds the rendered lines to 'notmuch tag --batch'; 'label'
without --dry-run applies them. Integration tests run the real notmuch on the
throwaway corpus database with the fake ollama server. Only 'notmuch missing'
and 'notmuch fails' are faked: the first by a PATH with no notmuch on it, the
second by a stand-in script named notmuch.
"""

import json
from pathlib import Path
from typing import Any, Dict, Set

import pytest

from email_labeler.notmuch_mail import NotmuchError, apply
from email_labeler.tag_lines import TAB_TAGS
from tests.helpers.corpus import CORPUS, NotmuchCorpus
from tests.helpers.env import set_local_env
from tests.helpers.fake_gmi import FakeGmi
from tests.helpers.fake_llm import FakeLLMServer
from tests.helpers.golden import GOLDEN_FILE
from tests.test_label_dry_run import GOLDEN_DRY_RUN, run_cli, run_cli_err

pytestmark = pytest.mark.notmuch


def _expected_tags(before: Set[str], actions: Dict[str, Any]) -> Set[str]:
    """The tags a message should carry after its golden decision is applied."""
    tags = set(before) | set(actions["labels"])
    if actions["tab"]:
        tags.add(TAB_TAGS[actions["tab"]])
    if actions["star"]:
        tags.add("flagged")
    if actions["archive"]:
        tags.discard("inbox")
    if actions["mark_as_read"]:
        tags.discard("unread")
    return tags


def _fake_notmuch(tmp_path: Path, real: str, fail_on: str) -> Path:
    """A PATH dir whose notmuch fails for the subcommand fail_on, else runs the real one."""
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir()
    fake = bin_dir / "notmuch"
    fake.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = "{fail_on}" ]; then echo "database is locked" >&2; exit 3; fi\n'
        f'exec "{real}" "$@"\n'
    )
    fake.chmod(0o755)
    return bin_dir


# ------------------------------------------------------------ end to end


def test_label_applies_the_golden_decisions(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    golden = json.loads(GOLDEN_FILE.read_text())
    before = {key: notmuch_db.tags(key) for key in CORPUS}

    code, out = run_cli(monkeypatch, capsys, "label", "--config", str(config_file))
    assert code == 0
    assert out == GOLDEN_DRY_RUN.read_text()  # the lines it applied, as --dry-run prints them

    for key, decision in golden.items():
        if "category" in decision:
            assert notmuch_db.tags(key) == _expected_tags(before[key], decision["actions"]), key
        else:  # skipped by the query: left as it was
            assert notmuch_db.tags(key) == before[key], key


def test_label_cold_outreach_is_labeled_and_archived(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _ = run_cli(monkeypatch, capsys, "label", "--config", str(config_file))
    assert code == 0
    tags = notmuch_db.tags("cold_outreach")
    assert "cold-outreach" in tags
    assert "inbox" not in tags


def test_label_stops_when_notmuch_tag_fails_and_marks_nothing_done(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake_gmi: FakeGmi,
) -> None:
    before = notmuch_db.run("dump")
    fake_notmuch = _fake_notmuch(tmp_path, notmuch_db.binary, fail_on="tag")
    set_local_env(monkeypatch, "PATH", f"{fake_notmuch}:{fake_gmi.bin_dir}")

    code, _, err = run_cli_err(monkeypatch, capsys, "label", "--config", str(config_file))
    assert code == 2
    assert "database is locked" in err
    assert fake_gmi.commands() == ["sync"]  # a failed run pushes nothing
    assert notmuch_db.run("dump") == before
    assert ollama.request_count == 1  # stopped at the first message, no more LLM calls


# ------------------------------------------------------------ apply itself


def test_apply_changes_the_tags_and_ignores_comments(notmuch_db: NotmuchCorpus) -> None:
    mid = CORPUS["personal"].message_id
    apply(["# main llm Dinner Saturday?", f"+main +personal -inbox -- id:{mid}"])
    assert notmuch_db.tags("personal") == {"main", "personal", "unread"}


def test_apply_nothing_runs_nothing(
    notmuch_db: NotmuchCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    set_local_env(monkeypatch, "PATH", str(empty))
    apply([])  # no notmuch needed, no error


def test_apply_notmuch_missing_is_a_clear_error(
    notmuch_db: NotmuchCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    set_local_env(monkeypatch, "PATH", str(empty))
    with pytest.raises(NotmuchError, match="notmuch not found"):
        apply([f"+main -- id:{CORPUS['personal'].message_id}"])


def test_apply_nonzero_exit_is_a_clear_error(
    notmuch_db: NotmuchCorpus, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = notmuch_db.run("dump")
    set_local_env(monkeypatch, "PATH", str(_fake_notmuch(tmp_path, notmuch_db.binary, fail_on="tag")))
    with pytest.raises(NotmuchError, match=r"exit 3.*database is locked"):
        apply([f"+main -- id:{CORPUS['personal'].message_id}"])
    assert notmuch_db.run("dump") == before
