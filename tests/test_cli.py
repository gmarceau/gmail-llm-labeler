"""gmail-llm's entry point (email_labeler/cli.py): the plumbum app's switches
and exit codes, llm-log, and what each verbosity shows. label, review-senders and validate-config have
their own test files."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List

import pytest
import yaml
from plumbum import local

from email_labeler import cli, cycle
from email_labeler import label as label_module
from email_labeler import review_senders as review_senders_module
from email_labeler.errors import CLIError
from email_labeler.review_senders import DEFAULT_SINCE


def _interaction_log(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "request_timestamp": 1_790_000_000,
                "response_timestamp": 1_790_000_004,
                "duration": 4.0,
                "processed_email": "Subject: Hello\nFrom: a@b.com",
                "response": '{"category": "main", "explanation": "x"}',
            },
            indent=2,
        )
        + "\n"
    )


def test_llm_log_takes_its_own_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "llm.json"
    _interaction_log(log)
    assert cli.main(["llm-log", "--log", str(log), "days"]) == 0
    assert "real=1" in capsys.readouterr().out


def test_llm_log_reads_the_log_the_config_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "from-config.json"
    _interaction_log(log)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "paths": {"llm_log_file": str(log)},
                "pipeline": {
                    "extract": {"lieer_maildir": "me.gmail/mail"},
                    "transform": {"model": "m", "categories": ["main"]},
                },
            }
        )
    )
    assert cli.main(["llm-log", "--config", str(config), "show"]) == 0
    assert "Hello" in capsys.readouterr().out


def test_llm_log_with_a_bad_config_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["llm-log", "--config", str(tmp_path / "nope.yaml"), "days"]) == 2
    assert "llm-log: error:" in capsys.readouterr().err


def test_no_command_prints_the_help_and_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 1
    assert "llm-log" in capsys.readouterr().out


@pytest.fixture
def restore_logging() -> Iterator[None]:
    names = ["", "email_labeler.label", "httpx"]
    levels = [logging.getLogger(n).level for n in names]
    handlers: List[logging.Handler] = list(logging.getLogger().handlers)
    yield
    for name, level in zip(names, levels, strict=True):
        logging.getLogger(name).setLevel(level)
    logging.getLogger().handlers[:] = handlers


@pytest.mark.usefixtures("restore_logging")
@pytest.mark.parametrize(
    "verbosity, label_info, other_info, debug",
    [(0, True, False, False), (1, True, True, False), (2, True, True, True)],
)
def test_verbosity(verbosity: int, label_info: bool, other_info: bool, debug: bool) -> None:
    """Default: warnings plus label's own INFO lines; -v: all INFO; -vv: DEBUG."""
    cli.setup_logging(verbosity)
    assert logging.getLogger("email_labeler.label").isEnabledFor(logging.INFO) is label_info
    assert logging.getLogger("email_labeler.classify").isEnabledFor(logging.INFO) is other_info
    assert logging.getLogger("email_labeler.classify").isEnabledFor(logging.DEBUG) is debug


# --- the plumbum app: each subcommand's switches and exit codes ---------------------


class Recorded:
    """What a subcommand handed to the module that does the work."""

    def __init__(self) -> None:
        self.config: str | None = "unset"
        self.calls: List[Dict[str, Any]] = []


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> Recorded:
    """Stub the config load and the work of label and review-senders: these
    tests check the switches only (the end-to-end tests run the real thing)."""
    rec = Recorded()
    loaded = SimpleNamespace(
        pipeline=SimpleNamespace(extract=SimpleNamespace(lieer_maildir="me.gmail/mail")),
        paths=object(),
    )

    def load(path: str | None = None) -> Any:
        rec.config = path
        return loaded

    def label_run(config: Any, limit: int | None, out: Any, **kwargs: Any) -> int:
        rec.calls.append({"limit": limit, **kwargs})
        return int(kwargs.get("dry_run", False) and limit == 13)  # 13 messages fail

    def review_run(config: Any, since: str, out: Any, **kwargs: Any) -> None:
        rec.calls.append({"since": since, **kwargs})

    monkeypatch.setattr(cli, "load_label_file", load)
    monkeypatch.setattr(cli, "setup_logging", lambda verbosity: rec.calls.append({"v": verbosity}))
    monkeypatch.setattr(label_module, "run", label_run)
    monkeypatch.setattr(cycle, "gmi_repo", lambda lieer_maildir: local.path("/no/such/repo"))
    monkeypatch.setattr(review_senders_module, "run", review_run)
    return rec


def run_app(*argv: str) -> int:
    """The plumbum app itself, as the bead asks: App.run(argv, exit=False)."""
    _, code = cli.GmailLLM.run(["gmail-llm", *argv], exit=False)
    return code


def test_label_switch_defaults(recorded: Recorded) -> None:
    assert run_app("label") == 0
    assert recorded.config is None
    assert recorded.calls == [
        {"v": 0},
        {"limit": None, "dry_run": False, "paths": recorded.calls[1]["paths"], "backend": "ollama"},
    ]


def test_label_every_switch(recorded: Recorded) -> None:
    assert run_app("label", "-c", "f.yml", "--dry-run", "--limit", "3",
                   "--backend", "openrouter", "-vv") == 0
    assert recorded.config == "f.yml"
    assert recorded.calls[0] == {"v": 2}
    assert recorded.calls[1]["limit"] == 3
    assert recorded.calls[1]["dry_run"] is True
    assert recorded.calls[1]["backend"] == "openrouter"


def test_label_long_forms(recorded: Recorded) -> None:
    assert run_app("label", "--config", "g.yml", "--verbose") == 0
    assert recorded.config == "g.yml"
    assert recorded.calls[0] == {"v": 1}


def test_label_unclassified_messages_exit_1(recorded: Recorded) -> None:
    assert cli.main(["label", "--dry-run", "--limit", "13"]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["label", "--backend", "openai"],
        ["label", "--backend", "OpenRouter"],
        ["label", "--limit", "many"],
        ["label", "--nope"],
        ["validate-config", "a.yml", "b.yml"],
        ["review-senders", "extra"],
    ],
)
def test_bad_switches_exit_2_and_run_nothing(recorded: Recorded, argv: List[str]) -> None:
    assert cli.main(argv) == 2
    assert recorded.calls == []


def test_an_unknown_command_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["nope"]) == 2
    assert "nope" in capsys.readouterr().err


def test_a_cli_error_exits_2_on_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(path: str | None = None) -> Any:
        raise CLIError("notmuch not found on PATH")

    monkeypatch.setattr(cli, "load_label_file", fail)
    assert cli.main(["review-senders"]) == 2
    assert capsys.readouterr().err == "review-senders: error: notmuch not found on PATH\n"


def test_review_senders_switches(recorded: Recorded) -> None:
    assert run_app("review-senders") == 0
    assert recorded.config is None
    assert recorded.calls == [{
        "since": DEFAULT_SINCE, "min_count": 1, "verbose": False,
        "write": False, "config_path": None,
    }]
    assert run_app(
        "review-senders", "-c", "f.yml", "--since", "30d", "--min-count", "3", "--verbose",
        "--write",
    ) == 0
    assert recorded.config == "f.yml"
    assert recorded.calls[-1] == {
        "since": "30d", "min_count": 3, "verbose": True, "write": True, "config_path": "f.yml",
    }


def test_review_senders_min_count_below_1_is_refused(recorded: Recorded) -> None:
    assert run_app("review-senders", "--min-count", "0") == 2
    assert recorded.calls == []


def test_validate_config_takes_one_optional_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: List[str | None] = []

    def load(path: str | None = None) -> Any:
        seen.append(path)
        raise CLIError("stop here")

    monkeypatch.setattr(cli, "load_label_file", load)
    assert cli.main(["validate-config"]) == 2
    assert cli.main(["validate-config", "x.yml"]) == 2
    assert seen == [None, "x.yml"]
    assert "validate-config: error: stop here" in capsys.readouterr().err


def test_help_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    for command in ("label", "review-senders", "validate-config", "llm-log"):
        assert command in out
    assert cli.main(["label", "--help"]) == 0
    out = capsys.readouterr().out
    for switch in ("--config", "--dry-run", "--limit", "--backend", "--verbose"):
        assert switch in out


def test_llm_log_switches_go_before_the_subcommand(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "llm.json"
    _interaction_log(log)
    assert run_app("llm-log", "--log", str(log), "runs", "--gap", "5") == 0
    assert "1 calls" in capsys.readouterr().out
    assert run_app("llm-log", "--log", str(log)) == 0  # bare: dump
    assert json.loads(capsys.readouterr().out)["subject"] == "Hello"
    assert run_app("llm-log", "--log", str(log), "show", "--since", "2030-01-01") == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "argv",
    [
        ["show", "--since", "yesterday"],
        ["runs", "--gap", "x"],
        ["days", "--real"],
        ["nope"],
    ],
)
def test_llm_log_bad_switches_exit_2(tmp_path: Path, argv: List[str]) -> None:
    log = tmp_path / "llm.json"
    _interaction_log(log)
    assert cli.main(["llm-log", "--log", str(log), *argv]) == 2
