"""Score an LLM against the category tags mail already carries (read-only).

    venv/bin/python -m email_labeler.model_eval --model granite4.2:8b \\
        --log-dir /tmp/eval/granite --corrections corrections.yaml

It does what 'label --dry-run' does, on mail that is already categorized:
notmuch_mail.search, then classify.classify_email (sender rule, else the
LLM, with escalation), with the model given here. It writes no tag. 'label'
itself skips categorized mail (label.exclude_done), so the eval runs the same
steps itself instead of calling label.run.

The ground truth is the message's category tag, unless the corrections file
(a YAML mapping, message id -> category) says otherwise: tags written before
a category existed are stale.

The report gives accuracy overall, per source and per truth category, the
LLM-call latency (p50, p95, the slowest, and the first call on its own, which
includes loading the model), the failures by kind (parse, timeout, error),
and every difference. The headline is the model's own accuracy: llm +
escalated + failed. Rule hits never ask the model, so they do not test it.

The LLM logs go to --log-dir, never to the default log directory.
"""

import json
import logging
import math
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Collection, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import httpx
import misty_config
import yaml
from plumbum import cli, local

from .classify import Categorize, EmailRecord, classify_email
from .errors import CLIError
from .label import BACKENDS, ERROR_LOG_NAME, LLM_LOG_NAME, make_llm
from .label_config import LabelConfig, LabelPaths, load_label_file
from .llm_service import LLMCategorizationError
from .notmuch_mail import search

logger = logging.getLogger(__name__)

# What --think takes; "default" sends nothing (transform.think as configured).
THINK_CHOICES = ("default", "false", "true", "low", "medium", "high")


@dataclass(frozen=True)
class Result:
    """One message: its truth, what the model said, and the LLM calls' times.

    source: rule, llm, escalated, or failed (the LLM call raised).
    failure: parse, timeout or error when source is failed.
    """

    message_id: str
    subject: str
    truth: str
    predicted: str | None
    source: str
    latencies: Tuple[float, ...] = ()
    failure: str | None = None

    @property
    def correct(self) -> bool:
        return self.predicted is not None and self.predicted == self.truth


@dataclass
class Score:
    correct: int = 0
    total: int = 0

    def add(self, ok: bool) -> None:
        self.total += 1
        self.correct += ok

    def __str__(self) -> str:
        rate = f"{self.correct / self.total:.1%}" if self.total else "-"
        return f"{self.correct}/{self.total} = {rate}"


@dataclass
class Report:
    overall: Score = field(default_factory=Score)
    model: Score = field(default_factory=Score)  # llm + escalated + failed: the headline
    by_source: Dict[str, Score] = field(default_factory=dict)
    by_category: Dict[str, Score] = field(default_factory=dict)  # model answers, by truth
    failures: Counter[str] = field(default_factory=Counter)
    calls: int = 0
    first_call: float | None = None
    p50: float | None = None
    p95: float | None = None
    max_call: float | None = None
    differences: List[Result] = field(default_factory=list)


def ground_truth(
    message_id: str, tags: Collection[str], categories: Sequence[str], corrections: Mapping[str, str]
) -> str:
    """The category a message should get: the correction, else its category
    tag ("" if none, "a+b" if several)."""
    if message_id in corrections:
        return corrections[message_id]
    return "+".join(sorted(set(tags) & set(categories)))


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile, p in (0, 1]."""
    ordered = sorted(values)
    return ordered[max(math.ceil(p * len(ordered)) - 1, 0)]


def score(results: Iterable[Result]) -> Report:
    report = Report()
    latencies: List[float] = []
    for r in results:
        report.overall.add(r.correct)
        report.by_source.setdefault(r.source, Score()).add(r.correct)
        if r.source != "rule":
            report.model.add(r.correct)
            report.by_category.setdefault(r.truth, Score()).add(r.correct)
        if r.failure:
            report.failures[r.failure] += 1
        if not r.correct:
            report.differences.append(r)
        latencies.extend(r.latencies)
    if latencies:
        report.calls = len(latencies)
        report.first_call = latencies[0]
        report.p50 = percentile(latencies, 0.5)
        report.p95 = percentile(latencies, 0.95)
        report.max_call = max(latencies)
    return report


def render(report: Report, model: str) -> str:
    def secs(value: float | None) -> str:
        return "-" if value is None else f"{value:.2f}s"

    lines = [
        f"model: {model}",
        f"messages: {report.overall.total}",
        f"model (llm+escalated+failed): {report.model}",
        f"overall: {report.overall}",
        "by source:",
        *(f"  {s}: {v}" for s, v in sorted(report.by_source.items())),
        "by truth category (model answers only):",
        *(f"  {c or '-'}: {v}" for c, v in sorted(report.by_category.items())),
        f"LLM calls: {report.calls}  first (cold load) {secs(report.first_call)}  "
        f"p50 {secs(report.p50)}  p95 {secs(report.p95)}  max {secs(report.max_call)}",
        "failures: " + (", ".join(f"{k}: {n}" for k, n in sorted(report.failures.items())) or "0"),
        "",
        "truth -> predicted (source) subject [id]",
        *(
            f"{r.truth or '-'} -> {r.predicted or r.failure} ({r.source}) {r.subject} "
            f"[id:{r.message_id}]"
            for r in sorted(report.differences, key=lambda r: (r.truth, r.predicted or "", r.subject))
        ),
    ]
    return "\n".join(lines) + "\n"


def failure_kind(error: BaseException) -> str:
    """parse (the answer did not parse), timeout, or error."""
    cause = error.__cause__ or error
    if isinstance(cause, httpx.TimeoutException):
        return "timeout"
    if isinstance(cause, ValueError):
        return "parse"
    return "error"


def default_query(categories: Sequence[str]) -> str:
    """The inbox the labeler triages (minus the two labels kept out of it),
    restricted to mail that carries a category tag."""
    tagged = " or ".join('tag:"' + c.replace('"', '""') + '"' for c in categories)
    return f"tag:inbox and not tag:CHAOC and not tag:paton-family and ({tagged})"


def message_tags(message_id: str) -> Set[str]:
    term = 'id:"' + message_id.replace('"', '""') + '"'
    return set(str(local["notmuch"]("search", "--output=tags", "--", term)).split())


def read_corrections(path: str | None, categories: Sequence[str]) -> Dict[str, str]:
    if path is None:
        return {}
    data = yaml.safe_load(local.path(path).read()) or {}
    if not isinstance(data, dict):
        raise CLIError(f"{path}: expected a mapping of message id -> category")
    bad = sorted(f"{k}: {v}" for k, v in data.items() if v not in categories)
    if bad:
        raise CLIError(f"{path}: not a configured category: {bad}")
    return {str(k): str(v) for k, v in data.items()}


def with_model(config: LabelConfig, backend: str, model: str | None, think: str) -> LabelConfig:
    """config with --model and --think applied to the transform block."""
    t = config.transform
    update: Dict[str, object] = {}
    if model and backend == "openrouter":
        update["openrouter"] = t.openrouter.model_copy(update={"model": model})
    elif model:
        update["model"] = model
    if think != "default":
        update["think"] = {"false": False, "true": True}.get(think, think)
    return config.model_copy(update={"transform": t.model_copy(update=update)})


def timed(categorize: Categorize, calls: List[float]) -> Categorize:
    """categorize, appending each call's duration (seconds) to calls."""

    def wrapper(content: str) -> Tuple[str, str]:
        start = time.monotonic()
        try:
            return categorize(content)
        finally:
            calls.append(time.monotonic() - start)

    return wrapper


def evaluate(
    config: LabelConfig,
    query: str,
    limit: int | None,
    corrections: Mapping[str, str],
    paths: LabelPaths,
    backend: str,
) -> List[Result]:
    llm = make_llm(config, paths, backend)
    categories = config.transform.categories
    records = search(query, limit, config.extract.lieer_maildir)
    logger.info(f"model eval: {len(records)} message(s) selected")
    results = []
    for n, rec in enumerate(records, 1):
        truth = ground_truth(rec["id"], message_tags(rec["id"]), categories, corrections)
        calls: List[float] = []
        categorize = timed(llm.categorize_email, calls)
        mail = EmailRecord(
            id=rec["id"],
            subject=rec["subject"],
            sender=rec["from"],
            content=rec["body"],
            received_date=rec["date"],
            headers=rec["headers"],
            has_unsubscribe=rec["has_unsubscribe"],
        )
        try:
            decision = classify_email(mail, config.transform, categorize)
            result = Result(
                rec["id"], rec["subject"], truth, decision.category, decision.source, tuple(calls)
            )
        except LLMCategorizationError as e:
            result = Result(
                rec["id"], rec["subject"], truth, None, "failed", tuple(calls), failure_kind(e)
            )
        logger.info(
            f"[{n}/{len(records)}] {result.truth} -> {result.predicted or result.failure} "
            f"({result.source}, {sum(calls):.1f}s) {result.subject}"
        )
        results.append(result)
    return results


class ModelEval(cli.Application):
    """Score a model against the category tags of already-categorized mail.

    Writes no tag. Prints the report; --results keeps one JSON line per message.
    """

    PROGNAME = "model-eval"

    config = cli.SwitchAttr(
        ["-c", "--config"], str, default=None,
        help="Configuration YAML file (default: config/default.yml + config/local.yml)",
    )
    model = cli.SwitchAttr("--model", str, default=None,
                           help="The model to score (default: the config's)")
    think = cli.SwitchAttr("--think", cli.Set(*THINK_CHOICES), default="default",
                           help="ollama's think field (default: as configured)")
    backend = cli.SwitchAttr(
        "--backend", cli.Set(*BACKENDS, case_sensitive=True), default="ollama",
        help="openrouter is a paid remote service: only a person runs it",
    )
    log_dir = cli.SwitchAttr("--log-dir", str, mandatory=True,
                             help="Where the LLM interaction and error logs go")
    corrections = cli.SwitchAttr("--corrections", cli.ExistingFile, default=None,
                                 help="YAML mapping of message id -> the right category")
    query = cli.SwitchAttr("--query", str, default=None,
                           help="notmuch query (default: categorized inbox mail)")
    limit = cli.SwitchAttr("--limit", int, default=None, help="Score at most this many messages")
    results = cli.SwitchAttr("--results", str, default=None,
                             help="Write one JSON line per message to this file")
    verbose = cli.Flag(["-v", "--verbose"], help="Log each message as it is scored")

    def main(self) -> int:
        backend = self.backend
        think = self.think
        assert isinstance(backend, str) and isinstance(think, str)
        logging.basicConfig(level=logging.INFO if self.verbose else logging.WARNING,
                            format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
        logger.setLevel(logging.INFO if self.verbose else logging.WARNING)
        loaded = load_label_file(self.config)
        config = with_model(loaded.pipeline, backend, self.model, think)
        log_dir = local.path(self.log_dir)
        log_dir.mkdir()
        paths = LabelPaths(
            llm_log_file=str(log_dir / LLM_LOG_NAME), error_log_file=str(log_dir / ERROR_LOG_NAME)
        )
        corrections = read_corrections(
            str(self.corrections) if self.corrections else None, config.transform.categories
        )
        query = self.query or default_query(config.transform.categories)
        results = evaluate(config, query, self.limit, corrections, paths, backend)
        model = config.transform.openrouter.model if backend == "openrouter" else config.transform.model
        think_note = f" (think: {config.transform.think})" if config.transform.think is not None else ""
        sys.stdout.write(render(score(results), model + think_note))
        if self.results:
            with open(self.results, "w", encoding="utf-8") as f:
                for r in results:
                    f.write(json.dumps(asdict(r)) + "\n")
        return 0


def main(argv: List[str] | None = None) -> int:
    """Run ModelEval; a CLIError or config error is printed as exit 2."""
    argv = sys.argv[1:] if argv is None else argv
    try:
        _, code = ModelEval.run(["model-eval", *argv], exit=False)
        return int(code)
    except (CLIError, misty_config.ConfigError) as e:
        print(f"model-eval: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
