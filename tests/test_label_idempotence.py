"""Idempotence by query (bead gmail-llm-labeler-9fs.4.2, slice 2b).

A message is done when it carries a category tag. 'label' leaves those out of
whatever extract.notmuch_query says, so there is no state file and no
database: a second run finds nothing to do, changes no tag and asks the LLM
nothing. The end-to-end tests run the CLI twice on the throwaway notmuch
database with the fake ollama server and count its requests.
"""

from pathlib import Path

import pytest
import yaml

from email_labeler.label import exclude_done
from tests.helpers.corpus import NotmuchCorpus
from tests.helpers.fake_llm import FakeLLMServer
from tests.test_label_dry_run import GOLDEN_DRY_RUN, run_cli

# ------------------------------------------------------------ the query, pure


def test_exclude_done_leaves_out_every_category_tag() -> None:
    assert exclude_done("tag:inbox", ["main", "cold-outreach"]) == (
        '(tag:inbox) and not (tag:"main" or tag:"cold-outreach")'
    )


def test_exclude_done_on_all_mail() -> None:
    # notmuch reads "*" as all mail only when it is the whole query.
    assert exclude_done(" * ", ["main"]) == 'not (tag:"main")'


def test_exclude_done_quotes_odd_category_names() -> None:
    assert exclude_done("tag:inbox", ['Low "quality" / spam']) == (
        '(tag:inbox) and not (tag:"Low ""quality"" / spam")'
    )


def test_exclude_done_needs_categories() -> None:
    with pytest.raises(ValueError, match="categories"):
        exclude_done("tag:inbox", [])


# ------------------------------------------------------------ end to end


@pytest.fixture(params=["default query", "query without the category exclusions"])
def any_query_config(request: pytest.FixtureRequest, config_file: Path) -> Path:
    """The golden config with the default query, and with a bare 'tag:inbox'
    that does not exclude categorized mail itself."""
    if request.param == "default query":
        return config_file
    data = yaml.safe_load(config_file.read_text())
    data["pipeline"]["extract"]["notmuch_query"] = "tag:inbox"
    config_file.write_text(yaml.safe_dump(data))
    return config_file


@pytest.mark.notmuch
def test_second_label_run_changes_nothing_and_asks_the_llm_nothing(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    any_query_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out = run_cli(monkeypatch, capsys, "label", "--config", str(any_query_config))
    assert code == 0
    assert out == GOLDEN_DRY_RUN.read_text()
    assert ollama.unscripted == 0
    requests_after_first_run = ollama.request_count
    tags_after_first_run = notmuch_db.run("dump")

    code, out = run_cli(monkeypatch, capsys, "label", "--config", str(any_query_config))
    assert code == 0
    assert out == ""
    assert ollama.request_count == requests_after_first_run
    assert notmuch_db.run("dump") == tags_after_first_run


@pytest.mark.notmuch
def test_dry_run_skips_categorized_mail_whatever_the_query(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    any_query_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The already-categorized corpus message is left out even by a bare 'tag:inbox'."""
    code, out = run_cli(
        monkeypatch, capsys, "label", "--config", str(any_query_config), "--dry-run"
    )
    assert code == 0
    assert out == GOLDEN_DRY_RUN.read_text()
    assert "already-categorized@corpus.test" not in out
