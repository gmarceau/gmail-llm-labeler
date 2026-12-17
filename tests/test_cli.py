"""gmail-llm's entry point (email_labeler/cli.py): the llm-log pass-through,
and what each verbosity shows. label, review-senders and validate-config have
their own test files."""

import json
import logging
from pathlib import Path
from typing import Iterator, List

import pytest
import yaml

from email_labeler import cli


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
