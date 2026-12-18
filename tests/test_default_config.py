"""The production settings in config/default.yml: categories, prompt, escalation,
tab routing (ported from the old pipeline's TestColdOutreachConfig, bead
gmail-llm-labeler-9fs.2.2).

default.yml points at the gitignored ../sender_rules.yaml, so the file is
loaded from a copy next to an empty rules file; only
test_sender_rules_use_cold_outreach_and_are_valid reads the real rules file,
and skips when it is absent (CI, a fresh clone).
"""

import shutil
from pathlib import Path

import pytest

from email_labeler.label import make_llm
from email_labeler.label_config import LabelConfig, LabelFile, load_label_file
from email_labeler.ollama_backend import OllamaBackend

REPO = Path(__file__).resolve().parent.parent
REPO_DEFAULT = REPO / "config" / "default.yml"
RULES_FILE = REPO / "sender_rules.yaml"


def load_default(tmp_path: Path) -> LabelFile:
    """default.yml alone (no local.yml), beside an empty rules file."""
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    shutil.copy(REPO_DEFAULT, config_dir / "default.yml")
    (tmp_path / "sender_rules.yaml").write_text("")
    return load_label_file(None, config_dir=str(config_dir))


@pytest.fixture
def prod_config(tmp_path: Path) -> LabelConfig:
    return load_default(tmp_path).pipeline


def test_category_present(prod_config: LabelConfig) -> None:
    assert "cold-outreach" in prod_config.transform.categories


def test_prompt_mentions_all_five_categories(prod_config: LabelConfig) -> None:
    prompt = prod_config.transform.user_prompt
    assert prompt is not None
    for cat in prod_config.transform.categories:
        assert cat in prompt
    # The CRITICAL RULES header must advertise five, not four.
    assert "5 categories" in prompt


def test_prompt_category_definitions_are_consistently_indented(prod_config: LabelConfig) -> None:
    """All `<category>:` definition lines share one indentation level.

    The prompt is a YAML literal block, so indentation is preserved verbatim
    into the model input; inconsistent indentation silently mangles it.
    """
    prompt = prod_config.transform.user_prompt or ""
    cats = prod_config.transform.categories
    indents = {
        len(line) - len(line.lstrip())
        for line in prompt.splitlines()
        if line.lstrip().startswith(tuple(f"{c}:" for c in cats))
    }
    assert len(indents) == 1, f"category definitions indented inconsistently: {indents}"


def test_prompt_has_no_whitespace_only_lines(prod_config: LabelConfig) -> None:
    """No line should be non-empty whitespace (a sign of a botched block edit)."""
    prompt = prod_config.transform.user_prompt or ""
    bad = [i for i, line in enumerate(prompt.splitlines()) if line != "" and line.strip() == ""]
    assert bad == [], f"whitespace-only prompt lines at: {bad}"


def test_prompt_explains_signals_block(prod_config: LabelConfig) -> None:
    """The prompt must describe the deterministic Signals block it may receive."""
    prompt = prod_config.transform.user_prompt or ""
    assert "Signals:" in prompt
    assert "ADVISORY" in prompt


def test_header_only_with_ten_line_escalation(prod_config: LabelConfig) -> None:
    """The first pass sees headers only, so escalation must be on; the second
    pass sees the first 10 body lines (where the recruiter/sales hook sits,
    before the signature and legal footer)."""
    assert prod_config.transform.llm_body_mode == "none"
    assert prod_config.transform.escalation.enabled is True
    assert prod_config.transform.escalation.body_head_lines == 10


def test_tab_routing(prod_config: LabelConfig) -> None:
    """Which Gmail tab each category goes to. Every category but cold-outreach
    gets its label plus its tab; cold-outreach has no tab, it is archived."""
    assert prod_config.load.category_tab_map == {
        "transaction": "updates",
        "newsletter": "forums",
        "marketing": "updates",
        "main": "primary",
    }
    assert prod_config.load.default_actions == ("apply_label", "apply_category_tab")
    assert set(prod_config.load.category_actions) == {"cold-outreach"}


def test_cold_outreach_is_labelled_and_archived_never_primary(prod_config: LabelConfig) -> None:
    assert prod_config.load.category_tab_map.get("cold-outreach") != "primary"
    actions = prod_config.load.category_actions["cold-outreach"]
    assert "apply_label" in actions
    assert "archive" in actions


def test_query_leaves_out_the_triage_labels(prod_config: LabelConfig) -> None:
    query = prod_config.extract.notmuch_query
    for excluded in ("CHAOC", "paton-family", *prod_config.transform.categories):
        assert f"not tag:{excluded}" in query


def test_sender_rules_file_points_at_the_repo_rules_file(prod_config: LabelConfig) -> None:
    assert prod_config.transform.sender_rules_file == "../sender_rules.yaml"


def test_sender_rules_use_cold_outreach_and_are_valid(tmp_path: Path) -> None:
    """The real rules (gitignored: real addresses) route some senders to
    cold-outreach, and every value is a category (load_label_file checks that)."""
    if not RULES_FILE.exists():
        pytest.skip("sender_rules.yaml is absent (gitignored)")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    shutil.copy(REPO_DEFAULT, config_dir / "default.yml")
    shutil.copy(RULES_FILE, tmp_path / "sender_rules.yaml")
    rules = load_label_file(None, config_dir=str(config_dir)).pipeline.transform.sender_rules
    if not rules:
        pytest.skip("sender_rules.yaml is present but empty")
    assert any(v == "cold-outreach" for v in rules.values())


def test_model_and_timeout_reach_the_llm_service(prod_config: LabelConfig, tmp_path: Path) -> None:
    """The yaml's service, model, think and timeout reach the LLM service
    label builds. granite4.2:8b (bead gmail-llm-labeler-338) thinks unless told
    not to, and then runs out of answer tokens: think must be false. Timeout
    60: ~8s warm, ~26s cold, up to ~39s cold under load."""
    assert prod_config.transform.llm_service == "ollama"
    service = make_llm(prod_config)
    assert isinstance(service.backend, OllamaBackend)
    assert service.model == "granite4.2:8b"
    assert service.backend.think is False
    assert service.backend.timeout == 60
