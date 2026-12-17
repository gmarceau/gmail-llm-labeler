"""Read-only analysis of the LLM interaction and categorization error logs.

Both logs are append-only files of back-to-back JSON objects — the
interaction log pretty-printed, the error log compact — so neither is
valid JSON or JSONL as a whole; they need an incremental raw_decode
walk (see llm_service._log_interaction and _log_error, the writers).

Production records are told from test-suite pollution structurally:
real prompts always start with the "Subject: " line built by
classify.build_email_content, while test fixtures pass bare strings like
"Test email".

The log files are the label config's paths: (--config FILE, or the config/
cascade), unless --log / --errors-log name them.

Bare invocation (no subcommand) dumps every record as one enriched
JSON line — pipe to yq/jq/grep for ad-hoc analysis; every filter
(production-only, time range, sender) is a select in the pipe tool.
The human subcommands (days/runs/show) summarize instead. The error
log needs no dump mode: it is already compact JSONL.
"""

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .label import ERROR_LOG_NAME, LLM_LOG_NAME, log_path
from .label_config import load_label_file

PRODUCTION_PREFIX = "Subject: "
RUN_GAP_MINUTES = 15  # calls within one run are at most minutes apart


class Record:
    """One parsed log entry (interaction or error shape)."""

    def __init__(self, raw: Dict[str, Any], time: datetime):
        self.raw = raw
        self.time = time

    @property
    def is_production(self) -> bool:
        email = self.raw.get("processed_email") or self.raw.get("email_preview") or ""
        return email.startswith(PRODUCTION_PREFIX)

    @property
    def backend(self) -> str:
        service = self.raw.get("service")
        model = self.raw.get("model", "?")
        return f"{service}/{model}" if service else str(model)

    @property
    def outcome(self) -> str:
        """Resolved category, or EMPTY / PARSE-FAIL / the error string."""
        if "response" not in self.raw:  # error-log record
            return str(self.raw.get("error", "?"))
        response = self.raw["response"] or ""
        if not response:
            return "EMPTY"
        try:
            parsed = json.loads(response)
        except (TypeError, json.JSONDecodeError):
            return "PARSE-FAIL"
        if isinstance(parsed, dict):
            return str(parsed.get("category", "?"))
        return "PARSE-FAIL"

    @property
    def first_line(self) -> str:
        email = self.raw.get("processed_email") or self.raw.get("email_preview") or ""
        return email.split("\n", 1)[0]

    @property
    def subject(self) -> str:
        line = self.first_line
        return line[len(PRODUCTION_PREFIX) :] if line.startswith(PRODUCTION_PREFIX) else line

    @property
    def sender(self) -> str:
        email = self.raw.get("processed_email") or ""
        for line in email.split("\n"):
            if line.startswith("From: "):
                return line[len("From: ") :]
        return ""

    def enriched(self) -> Dict[str, Any]:
        """Flat, pipe-friendly projection: one JSON line per record."""
        explanation = None
        if self.raw.get("response"):
            try:
                parsed = json.loads(self.raw["response"])
            except (TypeError, json.JSONDecodeError):
                parsed = None
            if isinstance(parsed, dict):
                explanation = parsed.get("explanation")
        return {
            "time": self.time.isoformat(timespec="seconds"),
            "is_production": self.is_production,
            "service": self.raw.get("service"),
            "model": self.raw.get("model"),
            "duration": self.raw.get("duration"),
            "outcome": self.outcome,
            "explanation": explanation,
            "subject": self.subject,
            "sender": self.sender,
            "email": self.raw.get("processed_email") or self.raw.get("email_preview") or "",
        }


def _record_time(raw: Dict[str, Any]) -> datetime:
    ts = raw.get("request_timestamp")
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(ts)
    stamp = raw.get("timestamp")
    if isinstance(stamp, str):
        return datetime.fromisoformat(stamp)
    raise SystemExit(f"error: record without a usable timestamp: {str(raw)[:200]}")


def load_records(path: str) -> List[Record]:
    """Parse a concatenated-JSON log file into records, oldest first."""
    file = Path(path)
    if not file.exists():
        raise SystemExit(f"error: log file not found: {path}")
    text = file.read_text()
    decoder = json.JSONDecoder()
    records: List[Record] = []
    i = 0
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            break
        try:
            raw, i = decoder.raw_decode(text, i)
        except json.JSONDecodeError as e:
            raise SystemExit(f"error: malformed JSON at byte {e.pos} in {path}") from e
        if not isinstance(raw, dict):
            raise SystemExit(f"error: non-object record at byte {i} in {path}")
        records.append(Record(raw, _record_time(raw)))
    return records


def split_runs(records: List[Record], gap_minutes: int = RUN_GAP_MINUTES) -> List[List[Record]]:
    """Split time-ordered records into contiguous runs at gaps > gap_minutes."""
    if not records:
        return []
    runs: List[List[Record]] = [[records[0]]]
    for rec in records[1:]:
        gap = (rec.time - runs[-1][-1].time).total_seconds() / 60
        if gap > gap_minutes:
            runs.append([rec])
        else:
            runs[-1].append(rec)
    return runs


def _outcome_counts(records: List[Record]) -> str:
    counts = Counter(r.outcome for r in records)
    return ", ".join(f"{k}={v}" for k, v in counts.most_common())


def _duration_line(run: List[Record]) -> str:
    durations = [r.raw["duration"] for r in run if "duration" in r.raw]
    if not durations:
        return ""
    return (
        f"mean {statistics.mean(durations):.1f}s  median {statistics.median(durations):.1f}s"
        f"  max {max(durations):.1f}s  total {sum(durations):.0f}s"
    )


def _selected_records(args: argparse.Namespace) -> List[Record]:
    path = _log_file(args, errors=getattr(args, "errors", False))
    records = load_records(path)
    if args.since:
        records = [r for r in records if r.time >= args.since]
    return records


def _visibility_filter(records: List[Record], args: argparse.Namespace) -> List[Record]:
    """Apply --real/--test if either was set."""
    if getattr(args, "real", False):
        return [r for r in records if r.is_production]
    if getattr(args, "test", False):
        return [r for r in records if not r.is_production]
    return records


def cmd_dump(args: argparse.Namespace) -> int:
    """Emit enriched records as JSON lines — pipe to yq/jq/grep."""
    records = _visibility_filter(_selected_records(args), args)
    for rec in records:
        print(json.dumps(rec.enriched(), ensure_ascii=False))
    return 0


def cmd_days(args: argparse.Namespace) -> int:
    by_date: Dict[str, List[Record]] = {}
    for rec in _selected_records(args):
        by_date.setdefault(rec.time.strftime("%Y-%m-%d"), []).append(rec)
    if not by_date:
        print("no records")
        return 0
    for date in sorted(by_date):
        day = by_date[date]
        production = [r for r in day if r.is_production]
        print(f"{date}  real={len(production)}  test={len(day) - len(production)}")
        if production:
            print(f"    {_outcome_counts(production)}")
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    records = [r for r in _selected_records(args) if r.is_production]
    if not records:
        print("no production records")
        return 0
    for run in split_runs(records, args.gap):
        print(
            f"{run[0].time:%Y-%m-%d %H:%M:%S} -> {run[-1].time:%H:%M:%S}"
            f"  {len(run)} calls  {_duration_line(run)}"
        )
        print(f"    {_outcome_counts(run)}")
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    records = _visibility_filter(_selected_records(args), args)
    for rec in records:
        if args.full:
            print(json.dumps(rec.raw, indent=2))
        else:
            duration = f"{rec.raw['duration']:6.1f}s" if "duration" in rec.raw else "     -"
            print(
                f"{rec.time:%Y-%m-%d %H:%M:%S}  {rec.backend:<24} {duration}"
                f"  {rec.outcome:<14} {rec.first_line}"
            )
    return 0


def _log_file(args: argparse.Namespace, errors: bool) -> str:
    """The log to read: --errors-log / --log when given, else the label
    config's paths: (read only then, so a named log needs no config)."""
    named: Optional[str] = args.errors_log if errors else args.log
    if named is not None:
        return named
    paths = load_label_file(args.config).paths
    if errors:
        return log_path(paths.error_log_file, ERROR_LOG_NAME)
    return log_path(paths.llm_log_file, LLM_LOG_NAME)


def _parse_since(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"expected YYYY-MM-DD[ HH:MM], got {value!r}"
        ) from e


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gmail-llm llm-log",
        description="Read-only analysis of the LLM interaction and error logs.",
    )
    parser.add_argument(
        "--config", "-c", default=None,
        help="the 'label' config whose paths: name the logs "
        "(default: config/default.yml + config/local.yml)",
    )
    parser.add_argument(
        "--log", default=None, help="interaction log file (default: the config's llm_log_file)"
    )
    parser.add_argument(
        "--errors-log", default=None,
        help="error log file (default: the config's error_log_file)",
    )
    sub = parser.add_subparsers(dest="command")

    def add(name: str, help: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help)
        sp.add_argument(
            "--since",
            type=_parse_since,
            metavar="YYYY-MM-DD[ HH:MM]",
            help="only records at/after this time",
        )
        return sp

    dump = add("dump", help="enriched records as JSON lines (pipe to yq/jq/grep)")
    dump.add_argument("--real", action="store_true", help="only production records")
    dump.add_argument("--test", action="store_true", help="only test-suite pollution")
    dump.set_defaults(func=cmd_dump)

    days = add("days", help="per-day counts, production vs test pollution")
    days.add_argument(
        "--errors", action="store_true", help="analyze the error log instead"
    )
    days.set_defaults(func=cmd_days)

    runs = add("runs", help="contiguous production runs (split at time gaps)")
    runs.add_argument(
        "--gap",
        type=int,
        default=RUN_GAP_MINUTES,
        metavar="MIN",
        help="gap in minutes that splits runs (default: %(default)s)",
    )
    runs.set_defaults(func=cmd_runs)

    show = add("show", help="one line per record")
    show.add_argument("--real", action="store_true", help="only production records")
    show.add_argument("--test", action="store_true", help="only test-suite pollution")
    show.add_argument("--full", action="store_true", help="print full JSON objects")
    show.add_argument("--errors", action="store_true", help="read the error log instead")
    show.set_defaults(func=cmd_show)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command is None:  # bare invocation: dump everything
        args.command = "dump"
        args.func = cmd_dump
        args.since = None
        args.real = False
        args.test = False
    try:
        code: int = args.func(args)
        return code
    except BrokenPipeError:
        # Downstream (head/grep/yq) closed the pipe — exit quietly.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
