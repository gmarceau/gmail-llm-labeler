"""The on-demand rule (bead gmail-llm-labeler-9fs.3.4, step 3d).

openrouter is a paid remote service, so it runs only when a person asks for
it on the command line: 'label --backend openrouter'. A config file cannot
choose it (it fails at load, saying to pass the flag), no flag means ollama,
and the scheduled command line never names it.

The end-to-end tests run on the throwaway notmuch database against the fake
LLM server; openrouter uses the dummy key file, never the real one.
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
import yaml
from misty_config import ConfigError
from plumbum import local

import email_labeler.openrouter_backend as openrouter_backend_module
from email_labeler import cli, cycle
from email_labeler import label as label_module
from email_labeler.label import make_llm
from email_labeler.label_config import LabelConfig
from email_labeler.ollama_backend import OllamaBackend
from email_labeler.openrouter_backend import OpenRouterBackend
from tests.helpers import DUMMY_KEY
from tests.helpers.corpus import NotmuchCorpus
from tests.helpers.fake_llm import OLLAMA_CHAT, OPENAI_CHAT, FakeLLMServer

REPO = Path(__file__).parent.parent
GOLDEN_DRY_RUN = Path(__file__).parent / "golden" / "dry_run.txt"
ON_DEMAND = "remote backends run only on demand: pass --backend openrouter"


def minimal() -> Dict[str, Any]:
    return {
        "pipeline": {
            "extract": {"lieer_maildir": "me.gmail/mail"},
            "transform": {
                "model": "qwen2.5:7b",
                "categories": ["transaction", "newsletter", "main"],
            },
        }
    }


def load(tmp_path: Path, data: Dict[str, Any]) -> LabelConfig:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return LabelConfig.from_yaml(str(path))


def run_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> Tuple[int, str, str]:
    monkeypatch.setattr(sys, "argv", ["gmail-llm", *args])
    code = cli.main()
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --- a config file cannot choose openrouter ---------------------------------------


@pytest.mark.parametrize("key", ["llm_service", "backend"])
def test_config_naming_openrouter_fails_at_load(tmp_path: Path, key: str) -> None:
    data = minimal()
    data["pipeline"]["transform"][key] = "openrouter"
    with pytest.raises(ConfigError, match=ON_DEMAND):
        load(tmp_path, data)


def test_validate_config_rejects_openrouter_with_exit_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = minimal()
    data["pipeline"]["transform"]["llm_service"] = "openrouter"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    code, _, err = run_cli(monkeypatch, capsys, "validate-config", str(path))
    assert code == 2
    assert ON_DEMAND in err


def test_the_openrouter_settings_block_still_loads(tmp_path: Path) -> None:
    """transform.openrouter (model, key_file) says how to call openrouter when
    the flag asks for it; it does not choose it."""
    data = minimal()
    data["pipeline"]["transform"]["openrouter"] = {"model": "some/model"}
    assert load(tmp_path, data).transform.llm_service == "ollama"


# --- the flag picks the backend ----------------------------------------------------


@pytest.fixture
def backends(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """The backend each 'label' run asks for (config load and run stubbed)."""
    seen: List[str] = []
    loaded = SimpleNamespace(
        pipeline=SimpleNamespace(extract=SimpleNamespace(lieer_maildir="me.gmail/mail")),
        paths=object(),
    )
    monkeypatch.setattr(cli, "load_label_file", lambda path=None: loaded)
    monkeypatch.setattr(cycle, "gmi_repo", lambda lieer_maildir: local.path("/no/such/repo"))

    def run(*args: Any, backend: str, **kwargs: Any) -> int:
        seen.append(backend)
        return 0

    monkeypatch.setattr(label_module, "run", run)
    return seen


def test_label_backend_defaults_to_ollama(backends: List[str]) -> None:
    _, code = cli.GmailLLM.run(["gmail-llm", "label"], exit=False)
    assert code == 0
    assert backends == ["ollama"]


def test_label_backend_accepts_openrouter(backends: List[str]) -> None:
    _, code = cli.GmailLLM.run(["gmail-llm", "label", "--backend", "openrouter"], exit=False)
    assert code == 0
    assert backends == ["openrouter"]


def test_label_backend_rejects_others(backends: List[str]) -> None:
    _, code = cli.GmailLLM.run(["gmail-llm", "label", "--backend", "openai"], exit=False)
    assert code == 2
    assert backends == []


def test_make_llm_without_a_backend_is_ollama(tmp_path: Path) -> None:
    llm = make_llm(load(tmp_path, minimal()))
    assert isinstance(llm.backend, OllamaBackend)
    assert llm.model == "qwen2.5:7b"


def test_make_llm_openrouter_takes_the_openrouter_block(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["transform"]["openrouter"] = {
        "model": "some/model",
        "key_file": "/nowhere/key",
    }
    data["pipeline"]["transform"]["timeout"] = 7
    llm = make_llm(load(tmp_path, data), backend="openrouter")
    assert isinstance(llm.backend, OpenRouterBackend)
    assert llm.service == "openrouter"
    assert llm.model == "some/model"
    assert llm.backend.key_file == "/nowhere/key"
    assert llm.backend.timeout == 7


def test_make_llm_rejects_an_unknown_backend(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="openai"):
        make_llm(load(tmp_path, minimal()), backend="openai")


# --- end to end ---------------------------------------------------------------------


@pytest.mark.notmuch
def test_label_without_the_flag_asks_ollama(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, _ = run_cli(monkeypatch, capsys, "label", "--config", str(config_file), "--dry-run")
    assert code == 0
    assert out == GOLDEN_DRY_RUN.read_text()
    assert ollama.request_count > 0
    assert {r["path"] for r in ollama.requests} == {OLLAMA_CHAT}


@pytest.mark.notmuch
def test_label_backend_openrouter_asks_openrouter(
    notmuch_db: NotmuchCorpus,
    ollama: FakeLLMServer,
    config_file: Path,
    dummy_key_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Same decisions, sent to the OpenAI-compatible route with the dummy key."""
    monkeypatch.setattr(openrouter_backend_module, "OPENROUTER_BASE_URL", ollama.openai_base_url)
    data = yaml.safe_load(config_file.read_text())
    data["pipeline"]["transform"]["openrouter"] = {"key_file": str(dummy_key_file)}
    config_file.write_text(yaml.safe_dump(data))

    code, out, _ = run_cli(
        monkeypatch, capsys,
        "label", "--config", str(config_file), "--dry-run", "--backend", "openrouter",
    )
    assert code == 0
    assert out == GOLDEN_DRY_RUN.read_text()
    assert ollama.request_count > 0
    assert {r["path"] for r in ollama.requests} == {OPENAI_CHAT}
    assert {r["headers"]["authorization"] for r in ollama.requests} == {f"Bearer {DUMMY_KEY}"}


# --- the scheduled command line ------------------------------------------------------


def test_the_scheduled_command_line_never_names_openrouter() -> None:
    """'task run' runs label by hand; it must never pick the paid remote
    backend."""
    tasks = yaml.safe_load((REPO / "Taskfile.yml").read_text())["tasks"]
    run = " ".join(tasks["run"]["cmds"])
    assert "gmail-llm label" in run
    assert "openrouter" not in run.lower()
