"""The config of 'label' (bead gmail-llm-labeler-9fs.4.4, slice 2d).

One pydantic model, same nesting as the old pipeline file (paths: and
pipeline: extract/transform/load), holding only the settings 'label' uses.
It fails fast at load: an unknown key, a wrong type, a missing required value
(lieer_maildir, model, categories), an unknown action or tab. A key the old
pipeline had and 'label' dropped gives one error that names every such key in
the file and says it was removed.

Loaded through misty-config (bead 9fs.10): --config FILE is that one file,
${VAR} references substituted; with no --config, the repo's config/default.yml
with config/local.yml deep-merged over it. Errors are misty_config.ConfigError.

Pure: no notmuch, no LLM. validate-config checks this config and exits 0 or 1.
"""

import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest
import yaml
from _pytest.capture import CaptureResult  # not re-exported by pytest
from misty_config import ConfigError
from pydantic import ValidationError

from email_labeler import cli
from email_labeler.label_config import (
    LabelConfig,
    LabelEscalation,
    LabelOpenRouter,
    LabelPaths,
    load_label_file,
)

EXAMPLE = Path(__file__).parent.parent / "examples" / "label.yaml"
REPO_DEFAULT = Path(__file__).parent.parent / "config" / "default.yml"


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


def write(tmp_path: Path, data: Dict[str, Any], name: str = "config.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data))
    return path


def load(tmp_path: Path, data: Dict[str, Any]) -> LabelConfig:
    return LabelConfig.from_yaml(str(write(tmp_path, data)))


# --- valid configs load ---------------------------------------------------------


def test_minimal_config_loads_with_defaults(tmp_path: Path) -> None:
    config = load(tmp_path, minimal())
    assert config.extract.lieer_maildir == "me.gmail/mail"
    assert config.extract.notmuch_query.startswith("tag:inbox")
    assert config.transform.llm_service == "ollama"
    assert config.transform.model == "qwen2.5:7b"
    assert config.transform.max_consecutive_failures == 5
    assert config.load.default_actions == ("apply_label",)
    assert config.load.category_actions == {}


def test_openrouter_block_defaults(tmp_path: Path) -> None:
    """Loading the config never reads the key file; the path is kept as written."""
    config = load(tmp_path, minimal())
    assert config.transform.openrouter.model == "z-ai/glm-5.3-flash"
    assert config.transform.openrouter.key_file == "~/.config/eca/openrouter.key"


def test_openrouter_block_is_read(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["transform"]["openrouter"] = {"model": "z-ai/glm-x", "key_file": "/k/or.key"}
    config = load(tmp_path, data)
    assert config.transform.openrouter == LabelOpenRouter(model="z-ai/glm-x", key_file="/k/or.key")


def test_think_is_unset_by_default(tmp_path: Path) -> None:
    assert load(tmp_path, minimal()).transform.think is None


@pytest.mark.parametrize("think", [False, True, "low", "medium", "high"])
def test_think_is_read(tmp_path: Path, think: object) -> None:
    data = minimal()
    data["pipeline"]["transform"]["think"] = think
    assert load(tmp_path, data).transform.think == think


def test_unknown_think_level_fails(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["transform"]["think"] = "max"
    with pytest.raises(ConfigError, match="think"):
        load(tmp_path, data)


def test_unknown_openrouter_key_fails(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["transform"]["openrouter"] = {"api_key": "sk-nope"}
    with pytest.raises(ConfigError, match="api_key"):
        load(tmp_path, data)


def test_full_config_loads(tmp_path: Path) -> None:
    data = minimal()
    data["paths"] = {"llm_log_file": "/tmp/x/llm.json", "error_log_file": "/tmp/x/err.log"}
    data["pipeline"]["extract"]["notmuch_query"] = "tag:inbox"
    data["pipeline"]["transform"].update(
        {
            "temperature": 0,
            "timeout": 45,
            "max_content_length": 6000,
            "max_consecutive_failures": 3,
            "gpt_oss_reasoning": "low",
            "sender_rules": {"substack.com": "newsletter"},
            "personal_domains": ["gmail.com"],
            "llm_body_mode": "none",
            "llm_body_head_lines": 20,
            "escalation": {"enabled": True, "body_head_lines": 10},
            "user_prompt": "{email_content}",
        }
    )
    data["pipeline"]["load"] = {
        "category_tab_map": {"transaction": "updates", "main": "primary"},
        "category_actions": {"newsletter": ["apply_label", "archive", "mark_as_read"]},
        "default_actions": ["apply_label", "apply_category_tab", "star"],
    }
    config = load(tmp_path, data)
    assert config.transform.max_consecutive_failures == 3
    assert config.transform.sender_rules == {"substack.com": "newsletter"}
    assert config.load.category_tab_map["main"] == "primary"


def test_the_example_loads() -> None:
    LabelConfig.from_yaml(str(EXAMPLE))


def test_the_repo_default_config_loads(tmp_path: Path) -> None:
    """config/default.yml, beside an empty rules file (the real one is
    gitignored; tests/test_default_config.py checks the settings)."""
    shutil.copy(REPO_DEFAULT, tmp_path / "default.yml")
    (tmp_path.parent / "sender_rules.yaml").write_text("")
    load_label_file(None, config_dir=str(tmp_path))


# --- layers: one file, or the config/ cascade; ${VAR} from the environment -------


def test_env_var_reference_is_substituted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LABEL_TEST_MODEL", "llama3:8b")
    data = minimal()
    data["pipeline"]["transform"]["model"] = "${LABEL_TEST_MODEL}"
    assert load(tmp_path, data).transform.model == "llama3:8b"


def test_unset_env_var_reference_fails_naming_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LABEL_TEST_MODEL", raising=False)
    data = minimal()
    data["pipeline"]["transform"]["model"] = "${LABEL_TEST_MODEL}"
    with pytest.raises(ConfigError, match="pipeline.transform.model"):
        load(tmp_path, data)


@pytest.mark.parametrize("key", ["LLM_LOG_FILE", "ERROR_LOG_FILE"])
def test_path_env_vars_do_not_override_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.setenv(key, str(tmp_path / "from-env"))
    data = minimal()
    data["paths"] = {"llm_log_file": "/x/llm.json", "error_log_file": "/x/err.log"}
    paths = load_label_file(str(write(tmp_path, data))).paths
    assert (paths.llm_log_file, paths.error_log_file) == ("/x/llm.json", "/x/err.log")


def test_config_file_ignores_a_sibling_local_yml(tmp_path: Path) -> None:
    write(tmp_path, {"pipeline": {"transform": {"model": "other"}}}, name="local.yml")
    assert load(tmp_path, minimal()).transform.model == "qwen2.5:7b"


def test_without_a_config_file_the_cascade_is_read(tmp_path: Path) -> None:
    write(tmp_path, minimal(), name="default.yml")
    write(tmp_path, {"pipeline": {"transform": {"model": "other"}}}, name="local.yml")
    config = load_label_file(None, config_dir=str(tmp_path)).pipeline
    assert config.transform.model == "other"  # local.yml wins
    assert config.transform.categories == ("transaction", "newsletter", "main")  # merged


def test_cascade_sender_rules_file_is_relative_to_the_config_dir(tmp_path: Path) -> None:
    (tmp_path / "rules.yaml").write_text(yaml.safe_dump({"sender_rules": {"a@b.com": "main"}}))
    write(tmp_path, minimal(), name="default.yml")
    write(tmp_path, {"pipeline": {"transform": {"sender_rules_file": "rules.yaml"}}}, name="local.yml")
    config = load_label_file(None, config_dir=str(tmp_path)).pipeline
    assert config.transform.sender_rules == {"a@b.com": "main"}


def test_cascade_checks_removed_keys_in_local_yml(tmp_path: Path) -> None:
    write(tmp_path, minimal(), name="default.yml")
    write(tmp_path, {"pipeline": {"sync": {}}}, name="local.yml")
    with pytest.raises(ConfigError, match="pipeline.sync"):
        load_label_file(None, config_dir=str(tmp_path))


def test_sender_rules_file_is_loaded(tmp_path: Path) -> None:
    (tmp_path / "rules.yaml").write_text(
        yaml.safe_dump({"sender_rules": {"a@b.com": "main"}, "personal_domains": ["gmail.com"]})
    )
    data = minimal()
    data["pipeline"]["transform"]["sender_rules_file"] = "rules.yaml"
    config = load(tmp_path, data)
    assert config.transform.sender_rules == {"a@b.com": "main"}
    assert config.transform.personal_domains == ("gmail.com",)


def test_sender_rules_file_replaces_inline_rules(tmp_path: Path) -> None:
    (tmp_path / "rules.yaml").write_text(yaml.safe_dump({"sender_rules": {"a@b.com": "main"}}))
    data = minimal()
    data["pipeline"]["transform"].update(
        {
            "sender_rules_file": "rules.yaml",
            "sender_rules": {"x.com": "newsletter"},
            "personal_domains": ["gmail.com"],
        }
    )
    config = load(tmp_path, data)
    assert config.transform.sender_rules == {"a@b.com": "main"}
    assert config.transform.personal_domains == ()


@pytest.mark.parametrize(
    "rules",
    [
        {"sender_rules": ["a@b.com"]},
        {"sender_rules": "newsletter"},
        {"personal_domains": {"gmail.com": 1}},
        {"personal_domains": "gmail.com"},
    ],
)
def test_wrongly_typed_sender_rules_file_fails_naming_it(
    tmp_path: Path, rules: Dict[str, Any]
) -> None:
    (tmp_path / "my_rules.yaml").write_text(yaml.safe_dump(rules))
    data = minimal()
    data["pipeline"]["transform"]["sender_rules_file"] = "my_rules.yaml"
    with pytest.raises(ConfigError, match="Invalid sender_rules_file .*my_rules.yaml"):
        load(tmp_path, data)


def test_empty_values_in_sender_rules_file_are_tolerated(tmp_path: Path) -> None:
    (tmp_path / "rules.yaml").write_text("sender_rules: []\npersonal_domains:\n")
    data = minimal()
    data["pipeline"]["transform"]["sender_rules_file"] = "rules.yaml"
    config = load(tmp_path, data)
    assert config.transform.sender_rules == {}
    assert config.transform.personal_domains == ()


def test_unknown_key_in_sender_rules_file_fails(tmp_path: Path) -> None:
    (tmp_path / "rules.yaml").write_text(yaml.safe_dump({"sender_rule": {}}))
    data = minimal()
    data["pipeline"]["transform"]["sender_rules_file"] = "rules.yaml"
    with pytest.raises(ConfigError, match="sender_rule.*rules.yaml|rules.yaml.*sender_rule"):
        load(tmp_path, data)


def test_missing_sender_rules_file_fails(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["transform"]["sender_rules_file"] = "gone.yaml"
    with pytest.raises(ConfigError, match="gone.yaml"):
        load(tmp_path, data)


def test_bad_rule_value_in_sender_rules_file_names_it(tmp_path: Path) -> None:
    (tmp_path / "rules.yaml").write_text(yaml.safe_dump({"sender_rules": {"x.com": "spam"}}))
    data = minimal()
    data["pipeline"]["transform"]["sender_rules_file"] = "rules.yaml"
    with pytest.raises(ConfigError, match=r"rules.yaml.*config.yaml.*\n.*x.com: spam"):
        load(tmp_path, data)


# --- a loaded config is frozen -----------------------------------------------------


@pytest.mark.parametrize(
    "section,field,value",
    [
        (None, "transform", None),
        ("extract", "notmuch_query", "tag:x"),
        ("transform", "model", "other"),
        ("transform", "sender_rules", {}),
        ("load", "default_actions", ("star",)),
    ],
)
def test_loaded_config_refuses_assignment(
    tmp_path: Path, section: str | None, field: str, value: Any
) -> None:
    config = load(tmp_path, minimal())
    target = getattr(config, section) if section else config
    with pytest.raises(ValidationError, match="frozen"):
        setattr(target, field, value)


def test_escalation_and_paths_are_frozen() -> None:
    with pytest.raises(ValidationError, match="frozen"):
        LabelEscalation().enabled = False  # type: ignore[misc]
    with pytest.raises(ValidationError, match="frozen"):
        LabelPaths().llm_log_file = "x"  # type: ignore[misc]


def test_loaded_collections_are_immutable(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["load"] = {"category_actions": {"main": ["apply_label"]}}
    config = load(tmp_path, data)
    assert config.transform.categories == ("transaction", "newsletter", "main")
    assert config.load.category_actions == {"main": ("apply_label",)}
    with pytest.raises(AttributeError):
        config.transform.categories.append("x")  # type: ignore[attr-defined]


# --- unknown keys and bad values fail ----------------------------------------------


@pytest.mark.parametrize(
    "where",
    [(), ("pipeline",), ("pipeline", "extract"), ("pipeline", "transform"), ("pipeline", "load")],
)
def test_unknown_key_fails(tmp_path: Path, where: Tuple[str, ...]) -> None:
    data = minimal()
    node = data
    for key in where:
        node = node.setdefault(key, {})
    node["sender_rule"] = {}
    with pytest.raises(ConfigError, match="sender_rule"):
        load(tmp_path, data)


def test_unknown_paths_key_fails(tmp_path: Path) -> None:
    data = minimal()
    data["paths"] = {"llm_logfile": "x"}
    with pytest.raises(ConfigError, match="llm_logfile"):
        load(tmp_path, data)


@pytest.mark.parametrize(
    "section,key",
    [("extract", "lieer_maildir"), ("transform", "model"), ("transform", "categories")],
)
def test_required_value_missing_fails(tmp_path: Path, section: str, key: str) -> None:
    data = minimal()
    del data["pipeline"][section][key]
    with pytest.raises(ConfigError, match=key):
        load(tmp_path, data)


def test_missing_pipeline_block_fails(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="pipeline"):
        load(tmp_path, {})


def test_bad_lieer_maildir_fails(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["extract"]["lieer_maildir"] = "/abs/path"
    with pytest.raises(ConfigError, match="lieer_maildir"):
        load(tmp_path, data)


def test_openai_service_fails(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["transform"]["llm_service"] = "openai"
    with pytest.raises(ConfigError, match="llm_service"):
        load(tmp_path, data)


def test_unknown_action_fails(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["load"] = {"category_actions": {"main": ["apply_label", "teleport"]}}
    with pytest.raises(ConfigError, match="teleport"):
        load(tmp_path, data)


def test_unknown_tab_fails(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["load"] = {"category_tab_map": {"main": "inbox"}}
    with pytest.raises(ConfigError, match="inbox"):
        load(tmp_path, data)


@pytest.mark.parametrize("setting", ["category_actions", "category_tab_map"])
def test_setting_for_an_unknown_category_fails(tmp_path: Path, setting: str) -> None:
    data = minimal()
    value = ["apply_label"] if setting == "category_actions" else "updates"
    data["pipeline"]["load"] = {setting: {"Marketing": value}}
    with pytest.raises(ConfigError, match="Marketing"):
        load(tmp_path, data)


def test_sender_rule_for_an_unknown_category_fails(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["transform"]["sender_rules"] = {"x.com": "spam"}
    with pytest.raises(ConfigError, match="x.com: spam"):
        load(tmp_path, data)


def test_sender_rule_value_is_case_sensitive(tmp_path: Path) -> None:
    """"Main" is not "main": the runtime lookup is case-sensitive."""
    data = minimal()
    data["pipeline"]["transform"]["sender_rules"] = {"a.com": "Main"}
    with pytest.raises(ConfigError, match="a.com: Main"):
        load(tmp_path, data)


def test_every_bad_sender_rule_is_listed(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["transform"]["sender_rules"] = {"a.com": "marketing", "b.com": "spam"}
    with pytest.raises(ConfigError) as e:
        load(tmp_path, data)
    assert "a.com: marketing" in str(e.value)
    assert "b.com: spam" in str(e.value)


@pytest.mark.parametrize("bad", ["/opt/mail/x.gmail/mail", "../x.gmail/mail", "x/../../y", ".", 'x"y', ""])
def test_bad_lieer_maildir_fails_each_way(tmp_path: Path, bad: str) -> None:
    data = minimal()
    data["pipeline"]["extract"]["lieer_maildir"] = bad
    with pytest.raises(ConfigError, match="lieer_maildir"):
        load(tmp_path, data)


@pytest.mark.parametrize(
    "key,value", [("gpt_oss_reasoning", "extreme"), ("timeout", "soon"), ("llm_body_mode", "all")]
)
def test_bad_transform_value_fails(tmp_path: Path, key: str, value: str) -> None:
    data = minimal()
    data["pipeline"]["transform"][key] = value
    with pytest.raises(ConfigError, match=key):
        load(tmp_path, data)


def test_ollama_base_url_is_read(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["transform"]["ollama_base_url"] = "http://gpu-box:11434/v1"
    assert load(tmp_path, data).transform.ollama_base_url == "http://gpu-box:11434/v1"


def test_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="nope.yaml"):
        LabelConfig.from_yaml(str(tmp_path / "nope.yaml"))


# --- removed keys are named --------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        ("paths", "database_file"),
        ("paths", "pipeline_log_dir"),
        ("pipeline", "dry_run"),
        ("pipeline", "sync"),
        ("pipeline", "monitoring"),
        ("pipeline", "extract", "gmail_query"),
        ("pipeline", "extract", "max_results"),
        ("pipeline", "transform", "skip_on_error"),
        ("pipeline", "load", "apply_labels"),
        ("pipeline", "load", "create_missing_labels"),
    ],
)
def test_removed_key_fails_with_its_name(tmp_path: Path, path: Tuple[str, ...]) -> None:
    data = minimal()
    node = data
    for key in path[:-1]:
        node = node.setdefault(key, {})
    node[path[-1]] = None  # present, whatever its value
    with pytest.raises(ConfigError) as e:
        load(tmp_path, data)
    message = str(e.value)
    assert ".".join(path) in message
    assert "removed" in message


def test_all_removed_keys_in_one_error(tmp_path: Path) -> None:
    data = minimal()
    data["pipeline"]["sync"] = {"database_path": "x.db"}
    data["pipeline"]["extract"]["gmail_query"] = "in:inbox"
    data["pipeline"]["load"] = {"apply_labels": True}
    with pytest.raises(ConfigError) as e:
        load(tmp_path, data)
    message = str(e.value)
    for key in ("pipeline.sync", "pipeline.extract.gmail_query", "pipeline.load.apply_labels"):
        assert key in message


# --- validate-config --------------------------------------------------------------


def validate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], path: Path
) -> Tuple[int, CaptureResult[str]]:
    monkeypatch.setattr(sys, "argv", ["gmail-llm", "validate-config", str(path)])
    code = cli.main()
    return code, capsys.readouterr()


def test_validate_config_ok_exits_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = validate(monkeypatch, capsys, write(tmp_path, minimal()))
    assert code == 0
    assert "valid" in out.out


def test_validate_config_unknown_key_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = minimal()
    data["pipeline"]["transform"]["modle"] = "x"
    code, out = validate(monkeypatch, capsys, write(tmp_path, data))
    assert code == 2
    assert "modle" in out.err


def test_validate_config_removed_key_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = minimal()
    data["pipeline"]["sync"] = {}
    code, out = validate(monkeypatch, capsys, write(tmp_path, data))
    assert code == 2
    assert "pipeline.sync" in out.err
    assert "removed" in out.err


def test_validate_config_without_a_file_reads_the_cascade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path, minimal(), name="default.yml")
    write(tmp_path, {"pipeline": {"transform": {"model": "from-local"}}}, name="local.yml")
    monkeypatch.setattr("email_labeler.label_config.default_config_dir", lambda: str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["gmail-llm", "validate-config"])
    code = cli.main()
    out = capsys.readouterr()
    assert code == 0
    assert "from-local" in out.out


def test_validate_config_missing_file_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = validate(monkeypatch, capsys, tmp_path / "nope.yaml")
    assert code == 2
    assert "nope.yaml" in out.err


# ------------------------------------------------ review: (9v3.4)


def test_review_block_defaults(tmp_path: Path) -> None:
    review = load_label_file(str(write(tmp_path, minimal()))).review
    assert (review.write_min_agreement, review.write_min_messages) == (0.8, 10)


def test_review_block_is_read(tmp_path: Path) -> None:
    data = minimal()
    data["review"] = {"write_min_agreement": 1, "write_min_messages": 3}
    review = load_label_file(str(write(tmp_path, data))).review
    assert (review.write_min_agreement, review.write_min_messages) == (1.0, 3)


@pytest.mark.parametrize("review", [
    {"write_min_agreement": 0},
    {"write_min_agreement": 1.5},
    {"write_min_messages": 0},
    {"write_min_messages": "ten"},
    {"min_count": 3},
])
def test_bad_review_block_fails_at_load(tmp_path: Path, review: Dict[str, Any]) -> None:
    data = minimal()
    data["review"] = review
    with pytest.raises(ConfigError, match="review"):
        load_label_file(str(write(tmp_path, data)))


def test_sender_rules_text_stands_for_the_file(tmp_path: Path) -> None:
    (tmp_path / "rules.yaml").write_text("sender_rules:\n  a@b.com: main\n")
    data = minimal()
    data["pipeline"]["transform"]["sender_rules_file"] = "rules.yaml"
    path = str(write(tmp_path, data))
    loaded = load_label_file(path, sender_rules_text="sender_rules:\n  c.com: newsletter\n")
    assert loaded.pipeline.transform.sender_rules == {"c.com": "newsletter"}
    with pytest.raises(ConfigError, match="configured categories"):
        load_label_file(path, sender_rules_text="sender_rules:\n  c.com: nope\n")
