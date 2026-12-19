"""The config of 'label': one pydantic model, checked in full at load.

A `paths:` block, a `review:` block and a `pipeline:` block with extract,
transform and load (the shape of the old pipeline's config, with only the
settings 'label' uses, under the same key names):

    paths:     llm_log_file, error_log_file
    review:    write_min_agreement, write_min_messages (review-senders --write)
    extract:   lieer_maildir (required), notmuch_query
    transform: llm_service (ollama only; see ON_DEMAND_ERROR), model (required), categories (required),
               temperature, think, gpt_oss_reasoning, max_content_length, timeout,
               max_consecutive_failures, system_prompt, user_prompt,
               sender_rules, personal_domains, sender_rules_file,
               llm_body_mode, llm_body_head_lines, escalation,
               ollama_base_url, openrouter (model, key_file)
    load:      category_actions, default_actions, category_tab_map

Loading goes through misty-config (load_label_file): with a file named
(--config FILE), that one file; with none, the repo's config/default.yml with
config/local.yml (gitignored) deep-merged over it. A string value of the form
${VAR} is replaced by that environment variable; no other environment variable
is read (LLM_LOG_FILE and the like do not override paths:).

Loading fails fast (misty_config.ConfigError): an unknown key, a wrong type,
a missing required value, an unknown action or tab, a setting for a category that is not
in the list, a sender rule whose value is not a category. A key the old
pipeline had and 'label' dropped (REMOVED_KEYS) gives one error that names
every such key in the file and says what replaced it.
"""

from typing import Any, Dict, List, Literal, Mapping, Tuple

import misty_config
import yaml
from plumbum import LocalPath, local
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .config import ConfigError
from .notmuch_mail import check_lieer_maildir
from .tag_lines import TAB_TAGS

# The inbox, minus two labels the user keeps out of triage, minus the category
# tags (label adds "not tag:<category>" for every category anyway).
DEFAULT_NOTMUCH_QUERY = (
    "tag:inbox and not tag:CHAOC and not tag:paton-family"
    " and not tag:main and not tag:marketing and not tag:newsletter"
    " and not tag:transaction and not tag:cold-outreach"
)

Action = Literal["apply_label", "archive", "mark_as_read", "star", "apply_category_tab"]

_NO_STATE = "label keeps no database: a message is done when it has a category tag"
_SKIPS = (
    "label always skips a message it cannot classify, and stops after "
    "transform.max_consecutive_failures failures in a row"
)

# Keys of the old pipeline config that 'label' does not read, with what to do
# instead. A key path is the chain of keys from the top of the file.
REMOVED_KEYS: Dict[Tuple[str, ...], str] = {
    ("paths", "database_file"): _NO_STATE,
    ("paths", "test_output_file"): "the test mode is gone",
    ("paths", "test_summary_file"): "the test mode is gone",
    ("paths", "pipeline_log_dir"): "label logs to stderr; the caller keeps the log",
    ("pipeline", "dry_run"): "use the --dry-run flag",
    ("pipeline", "continue_on_error"): _SKIPS,
    ("pipeline", "max_retries"): "label does not retry; the next run picks the message up again",
    ("pipeline", "sync"): _NO_STATE,
    ("pipeline", "monitoring"): "metrics are gone; use -v for more log output",
    ("pipeline", "extract", "source"): "label reads mail only through notmuch",
    ("pipeline", "extract", "gmail_query"): "use pipeline.extract.notmuch_query",
    ("pipeline", "extract", "batch_size"): "label reads the whole query result",
    ("pipeline", "extract", "max_results"): "use the --limit flag",
    ("pipeline", "transform", "skip_on_error"): _SKIPS,
    ("pipeline", "load", "apply_labels"): "the category tag is always written: it marks a message done",
    ("pipeline", "load", "create_missing_labels"): "notmuch tags need no creating",
}


def removed_keys_in(data: Any) -> List[str]:
    """The REMOVED_KEYS present in a loaded yaml mapping, as dotted names."""
    found = []
    for path in REMOVED_KEYS:
        node = data
        for key in path[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict) and path[-1] in node:
            found.append(path)
    return [f"{'.'.join(p)} ({REMOVED_KEYS[p]})" for p in found]


def read_sender_rules_relative_to(
    sender_rules_file: str, base_dir: LocalPath, config_path: str, text: str | None = None
) -> Tuple[Dict[str, Any], str]:
    """Read a sender_rules_file relative to base_dir (the directory of the
    config file, or the config/ directory of the cascade). Returns its
    {sender_rules, personal_domains} (both always present, empty when the file
    leaves them out or empty) and the path it was read from, for errors.

    With text, that text is read as the file's content and the file is not
    opened (review-senders --write checks a new text before writing it).

    Checks the file's shape only (a mapping with no other keys); the caller
    checks the value types."""
    rules_file = base_dir / sender_rules_file
    rules_path = str(rules_file)
    try:
        rules_data = yaml.safe_load(rules_file.read() if text is None else text) or {}
    except OSError as e:
        raise ConfigError(
            f"Could not read sender_rules_file {sender_rules_file!r} "
            f"(resolved to {rules_path!r}, from {config_path!r}): {e}"
        ) from e
    if not isinstance(rules_data, dict):
        raise ConfigError(f"sender_rules_file {rules_path!r} must contain a top-level mapping")
    unknown_rules = set(rules_data) - {"sender_rules", "personal_domains"}
    if unknown_rules:
        raise ConfigError(
            f"Unknown key(s) in sender_rules_file {rules_path!r}: "
            f"{', '.join(sorted(unknown_rules))}. "
            "Expected only 'sender_rules' and 'personal_domains'."
        )
    # The `or {}`/`or []` keep empty values tolerated.
    rules = {
        "sender_rules": rules_data.get("sender_rules") or {},
        "personal_domains": rules_data.get("personal_domains") or [],
    }
    return rules, rules_path


def invalid_sender_rules_file(e: ValidationError, rules_path: str, config_path: str) -> ConfigError:
    """The error for a sender_rules_file whose values have the wrong type."""
    return ConfigError(f"Invalid sender_rules_file {rules_path!r} (from {config_path!r}):\n{e}")


def check_sender_rule_values(
    transform: "LabelTransform", rules_source: str, config_path: str
) -> None:
    """Every sender rule value must be one of the categories, case-sensitively.

    The runtime lookups are case-sensitive, so a capitalized "Marketing"
    against a "marketing" category would silently never match. Lists every
    offender in one error.
    """
    invalid_rules = sorted(
        f"{sender}: {category}"
        for sender, category in transform.sender_rules.items()
        if category not in transform.categories
    )
    if invalid_rules:
        source = (
            f"{rules_source!r} (referenced from {config_path!r})"
            if rules_source != config_path
            else f"{rules_source!r}"
        )
        raise ConfigError(
            f"Invalid sender_rules in {source}: rule values must be one of the "
            f"configured categories {list(transform.categories)} (case-sensitive). "
            f"Offending rule(s):\n  " + "\n  ".join(invalid_rules)
        )


class _Strict(BaseModel):
    """Unknown keys fail; a built model cannot be changed."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class LabelPaths(_Strict):
    """The `paths:` block: where the LLM logs go. Unset, a log goes to the
    default log directory (see label.make_llm)."""

    llm_log_file: str | None = None
    error_log_file: str | None = None


class LabelExtract(_Strict):
    """Which mail to classify."""

    # lieer's Maildir, relative to notmuch's database.path, e.g. "me.gmail/mail".
    # notmuch_mail.search() puts path:"<lieer_maildir>/**" in front of the
    # query, so mail outside it is never read.
    lieer_maildir: str
    notmuch_query: str = DEFAULT_NOTMUCH_QUERY

    @field_validator("lieer_maildir")
    @classmethod
    def _check_lieer_maildir(cls, value: str) -> str:
        return check_lieer_maildir(value)


class LabelEscalation(_Strict):
    """Second LLM pass with the body head, for an unruled company-domain
    sender the header-only pass called `main` (see classify.should_escalate)."""

    enabled: bool = True
    body_head_lines: int = 10


class LabelOpenRouter(_Strict):
    """The openrouter backend (openrouter_backend.py). Loading the config never
    reads the key file; the backend reads it at each request."""

    # Slug confirmed against OpenRouter's public model list on 2026-12-17
    # (step 3e). The slug "glm-5.3:flash" is not in it.
    model: str = "z-ai/glm-5.3-flash"
    # A file holding only the API key; ~ is expanded when it is read.
    key_file: str = "~/.config/eca/openrouter.key"


# openrouter is paid and remote, so only a person picks it, on the command
# line ('label --backend openrouter'); a config file that names it fails.
ON_DEMAND_BACKENDS = ("openrouter",)
ON_DEMAND_ERROR = "remote backends run only on demand: pass --backend openrouter"


class LabelTransform(_Strict):
    """How to classify.

    llm_service is always ollama. openrouter (the `openrouter:` block says how
    to call it) is chosen only by 'label --backend openrouter'.
    """

    llm_service: Literal["ollama"] = "ollama"
    model: str
    categories: Tuple[str, ...] = Field(min_length=1)
    temperature: float = 0.0
    # ollama's think switch, sent as is: false/true, or a level for models
    # that take one. None (unset) sends nothing, so the model's own default
    # holds; newer models think by default (ollama_backend.OllamaBackend).
    think: bool | Literal["low", "medium", "high"] | None = None
    gpt_oss_reasoning: Literal["low", "medium", "high"] = "medium"
    max_content_length: int = 4000
    timeout: int = 30
    max_consecutive_failures: int = Field(default=5, ge=1)
    system_prompt: str | None = None
    user_prompt: str | None = None
    sender_rules: Mapping[str, str] = {}  # full address or registered domain -> category
    personal_domains: Tuple[str, ...] = ()
    sender_rules_file: str | None = None  # relative to the config file
    llm_body_mode: Literal["none", "head", "full"] = "none"
    llm_body_head_lines: int = 20
    escalation: LabelEscalation = LabelEscalation()
    # Where ollama listens, ending in /v1. None: ollama_backend.OLLAMA_BASE_URL
    # (http://localhost:11434/v1). Write ${OLLAMA_BASE_URL} to read it from the
    # environment.
    ollama_base_url: str | None = None
    openrouter: LabelOpenRouter = LabelOpenRouter()

    @model_validator(mode="before")
    @classmethod
    def _check_on_demand(cls, data: Any) -> Any:
        """A config naming openrouter as its backend (under llm_service, or a
        `backend:` key) gets the on-demand error, not a bare type error."""
        if isinstance(data, dict) and any(
            data.get(key) in ON_DEMAND_BACKENDS for key in ("llm_service", "backend")
        ):
            raise ValueError(ON_DEMAND_ERROR)
        return data


class LabelLoad(_Strict):
    """What each category does to a message (see label.decision_for)."""

    category_actions: Mapping[str, Tuple[Action, ...]] = {}
    default_actions: Tuple[Action, ...] = ("apply_label",)
    category_tab_map: Mapping[str, str] = {}

    @field_validator("category_tab_map")
    @classmethod
    def _check_tabs(cls, value: Mapping[str, str]) -> Mapping[str, str]:
        bad = sorted(f"{c}: {t}" for c, t in value.items() if t not in TAB_TAGS)
        if bad:
            raise ValueError(f"unknown tab(s) {bad}; expected one of {sorted(TAB_TAGS)}")
        return value


class LabelConfig(_Strict):
    """The `pipeline:` block, as 'label' reads it."""

    extract: LabelExtract
    transform: LabelTransform
    load: LabelLoad = LabelLoad()

    @model_validator(mode="after")
    def _check_categories_known(self) -> "LabelConfig":
        categories = set(self.transform.categories)
        for name, mapping in (
            ("category_actions", self.load.category_actions),
            ("category_tab_map", self.load.category_tab_map),
        ):
            unknown = sorted(set(mapping) - categories)
            if unknown:
                raise ValueError(
                    f"load.{name} names categories that are not in transform.categories: "
                    f"{unknown}"
                )
        return self

    @classmethod
    def from_yaml(cls, path: str) -> "LabelConfig":
        """The `pipeline:` block of one config file (see load_label_file)."""
        return load_label_file(path).pipeline


class LabelReview(_Strict):
    """The `review:` block: which suggestions 'review-senders --write' adds
    to the sender_rules_file. The printed report does not use it."""

    # The suggested category's share of the sender's category-tagged mail.
    write_min_agreement: float = Field(default=0.8, gt=0, le=1)
    # The sender's messages in the --since window, tagged or not.
    write_min_messages: int = Field(default=10, ge=1)


class LabelFile(_Strict):
    """The whole file: `paths:`, `review:` and `pipeline:`. Unknown top-level
    keys fail."""

    paths: LabelPaths = LabelPaths()
    review: LabelReview = LabelReview()
    pipeline: LabelConfig

    @model_validator(mode="before")
    @classmethod
    def _check_removed_keys(cls, data: Any) -> Any:
        removed = removed_keys_in(data)
        if removed:
            raise ValueError("key(s) that were removed; delete them:\n  " + "\n  ".join(removed))
        return data


def default_config_dir() -> str:
    """The repo's config/ directory (config/default.yml and config/local.yml)."""
    return str(misty_config.find_config_dir(__file__))


def config_base_dir(path: str | None = None, config_dir: str | None = None) -> LocalPath:
    """The directory a sender_rules_file is relative to: the directory of the
    file path, or without one config_dir (default: default_config_dir())."""
    if path is not None:
        return local.path(path).dirname
    return local.path(config_dir or default_config_dir())


def sender_rules_file_path(
    loaded: LabelFile, path: str | None = None, config_dir: str | None = None
) -> LocalPath | None:
    """Where the sender_rules_file of a config loaded with (path, config_dir)
    is, or None when the config names none (inline rules)."""
    rules_file = loaded.pipeline.transform.sender_rules_file
    return config_base_dir(path, config_dir) / rules_file if rules_file else None


def load_label_file(
    path: str | None = None,
    config_dir: str | None = None,
    *,
    sender_rules_text: str | None = None,
) -> LabelFile:
    """Load and check the config of 'label'. Raises misty_config.ConfigError.

    With path, that one file; without, the misty cascade in config_dir
    (default: default_config_dir()). A sender_rules_file is relative to the
    file, or to config_dir. With sender_rules_text, that text stands for the
    content of the sender_rules_file (review-senders --write checks a new text
    this way before writing it); ignored when the config names no such file.
    """
    base_dir = config_base_dir(path, config_dir)
    if path is not None:
        source = path
        loaded = misty_config.load_file(path, LabelFile)
    else:
        source = str(base_dir)
        loaded = misty_config.load(source, LabelFile)

    # The models are frozen, so a sender_rules_file is merged into the dumped
    # config and the whole file is built again. The first build passed, so an
    # error now can only come from the rules file's values.
    transform = loaded.pipeline.transform
    rules_source = source
    if transform.sender_rules_file:
        rules, rules_source = read_sender_rules_relative_to(
            transform.sender_rules_file, base_dir, source, sender_rules_text
        )
        data = loaded.model_dump()
        data["pipeline"]["transform"].update(rules)
        try:
            loaded = LabelFile.model_validate(data)
        except ValidationError as e:
            raise invalid_sender_rules_file(e, rules_source, source) from e

    check_sender_rule_values(loaded.pipeline.transform, rules_source, source)
    return loaded
