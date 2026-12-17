#!/usr/bin/env python3
"""Command-line interface for the ETL pipeline."""

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import misty_config
import pydash
import yaml

from .. import label as label_module
from ..config import PathConfig
from ..database import EmailDatabase
from ..errors import CLIError
from ..gmail_utils import extract_address, extract_domain
from ..label_config import default_config_dir, load_label_file
from .config import PipelineConfig
from .orchestrator import EmailPipeline

_log = logging.getLogger(__name__)

# Backward-compatible alias; extract_domain now lives in gmail_utils to avoid an
# import cycle (transform_stage needs it too, and it must not import from cli).
_extract_domain = extract_domain


class _ExecuteOnlyInfo(logging.Filter):
    """At default verbosity, suppress INFO messages not from execute().

    A record may opt out of this suppression by setting `always_show=True`
    (via `logger.info(..., extra={"always_show": True})`) — used for output
    the user must see regardless of verbosity, e.g. the per-email dry-run line.
    """
    def filter(self, record):
        if record.levelno != logging.INFO:
            return True
        if getattr(record, "always_show", False):
            return True
        return record.funcName == "execute"


def setup_logging(verbosity: int, log_file=None):
    """Set up logging based on verbosity level, optionally also to a file.

    log_file, when given, attaches a FileHandler to the root logger so every
    record (console output included) is also written there — this is what lets
    a scheduled run (no terminal of its own) leave a diagnosable trail, while an
    interactive run still sees the same output live via the existing console
    handler. The handler is added directly rather than through
    basicConfig(handlers=...): email_labeler.config already runs its own
    basicConfig() at import time, so this module's call is a no-op for anything
    but the explicit setLevel below.
    """
    levels = [logging.INFO, logging.INFO, logging.DEBUG]
    level = levels[min(verbosity, len(levels) - 1)]
    fmt = "%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt)
    root = logging.getLogger()
    root.setLevel(level)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        root.addHandler(file_handler)

    if verbosity == 0:
        _f = _ExecuteOnlyInfo()
        for handler in root.handlers:
            handler.addFilter(_f)

    logging.getLogger("httpx").setLevel(logging.WARNING)


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        description="Email Auto-Labeler ETL Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default configuration
  %(prog)s run

  # Run with custom config file
  %(prog)s run --config my_config.yaml

  # Run in dry-run mode
  %(prog)s run --dry-run

  # Run in preview mode
  %(prog)s run --preview

  # Run specific stage only
  %(prog)s run-stage extract --config my_config.yaml

  # Generate sample configuration
  %(prog)s generate-config --output my_config.yaml
        """,
    )

    # Add subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run the complete pipeline")
    run_parser.add_argument("--config", "-c", type=str, help="Path to configuration YAML file")
    run_parser.add_argument("--dry-run", action="store_true", help="Run without making any changes")
    run_parser.add_argument("--preview", action="store_true", help="Preview what would be done")
    run_parser.add_argument("--test", action="store_true", help="Run in test mode with mock data")
    run_parser.add_argument("--source", choices=["gmail", "database"], help="Override data source")
    run_parser.add_argument("--query", type=str, help="Override Gmail query")
    run_parser.add_argument("--limit", type=int, help="Limit number of emails to process")
    run_parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v for INFO, -vv for DEBUG)",
    )

    # Run stage command
    stage_parser = subparsers.add_parser("run-stage", help="Run a specific stage")
    stage_parser.add_argument(
        "stage", choices=["extract", "transform", "load", "sync"], help="Stage to run"
    )
    stage_parser.add_argument("--config", "-c", type=str, help="Path to configuration YAML file")
    stage_parser.add_argument("--input", type=str, help="Input data file (JSON) for the stage")
    stage_parser.add_argument("--output", type=str, help="Output file (JSON) to save stage results")
    stage_parser.add_argument(
        "--dry-run", action="store_true", help="Run without making any changes"
    )
    stage_parser.add_argument(
        "-v", "--verbose", action="count", default=0, help="Increase verbosity"
    )

    # Generate config command
    config_parser = subparsers.add_parser(
        "generate-config", help="Generate a sample configuration file"
    )
    config_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="pipeline_config.yaml",
        help="Output path for configuration file",
    )
    config_parser.add_argument(
        "--full", action="store_true", help="Generate full configuration with all options"
    )

    # Validate config command
    validate_parser = subparsers.add_parser(
        "validate-config", help="Check a config file for 'label'"
    )
    validate_parser.add_argument(
        "config", type=str, nargs="?",
        help="Configuration file to validate (default: config/default.yml + config/local.yml)",
    )

    # Show metrics command
    metrics_parser = subparsers.add_parser("show-metrics", help="Show metrics from the last run")
    metrics_parser.add_argument(
        "--file", type=str, default="pipeline_metrics.json", help="Path to metrics file"
    )

    # Review senders command
    # label (the notmuch path, bead gmail-llm-labeler-cdj.4)
    label_parser = subparsers.add_parser(
        "label", help="Classify mail from notmuch and write the tags (notmuch tag --batch)"
    )
    label_parser.add_argument("--config", "-c", type=str,
                              help="Configuration YAML file, read alone "
                                   "(default: config/default.yml + config/local.yml)")
    label_parser.add_argument("--dry-run", action="store_true",
                              help="Print the tag lines; write no tag")
    label_parser.add_argument("--limit", type=int, help="Classify at most this many messages")
    label_parser.add_argument(
        "--backend", choices=label_module.BACKENDS, default="ollama",
        help="The LLM to ask (default ollama). openrouter is a paid remote service: "
        "it runs only when this flag names it, never from the config",
    )
    label_parser.add_argument("-v", "--verbose", action="count", default=0,
                              help="Increase verbosity (-v for INFO, -vv for DEBUG)")

    review_parser = subparsers.add_parser(
        "review-senders",
        help="List senders not yet covered by sender_rules, as pasteable rule candidates (YAML)",
    )
    review_parser.add_argument(
        "--config", "-c", type=str, default="config_production_7b.yaml",
        help="Path to configuration YAML file (used for DB path and existing sender_rules)",
    )

    return parser


def run_pipeline(args):
    """Run the complete pipeline."""
    # Load configuration
    if args.config:
        config = PipelineConfig.from_yaml(args.config)
        logging.info(f"Loaded configuration from {args.config}")
    else:
        config = PipelineConfig.from_env()
        logging.info("Using configuration from environment")

    # Override configuration with command-line arguments
    if args.source:
        config.extract.source = args.source
    if args.query:
        config.extract.gmail_query = args.query
    if args.limit:
        config.extract.max_results = args.limit
        config.extract.batch_size = min(args.limit, config.extract.batch_size)

    # Create and run pipeline
    pipeline = EmailPipeline(config)

    result = pipeline.run(dry_run=args.dry_run, preview_mode=args.preview, test_mode=args.test)

    logging.info("\n" + "=" * 60)
    logging.info("PIPELINE RUN COMPLETE")
    logging.info("=" * 60)
    logging.info(f"Run ID: {result.run_id}")
    logging.info(f"Duration: {(result.end_time - result.start_time).total_seconds():.2f} seconds")
    logging.info(f"Stages completed: {', '.join(result.stages_completed)}")
    logging.info(f"Emails processed: {result.emails_processed}")
    logging.info(f"Successful: {result.successful}")
    logging.info(f"Failed: {result.failed}")

    if result.errors:
        logging.error(f"Errors: {len(result.errors)}")
        for error in result.errors[:5]:
            logging.error(f"  - {error}")
        if len(result.errors) > 5:
            logging.error(f"  ... and {len(result.errors) - 5} more")

    logging.info("=" * 60)

    return 0 if result.failed == 0 else 1


def run_stage(args):
    """Run a specific stage."""
    import json

    # Load configuration
    if args.config:
        config = PipelineConfig.from_yaml(args.config)
    else:
        config = PipelineConfig.from_env()

    # Load input data if provided
    input_data = None
    if args.input:
        with open(args.input) as f:
            input_data = json.load(f)
        logging.info(f"Loaded input data from {args.input}")

    # Create pipeline and run stage
    pipeline = EmailPipeline(config)

    try:
        result = pipeline.run_stage(args.stage, input_data, dry_run=args.dry_run)

        # Save output if requested
        if args.output and result is not None:
            # Convert result to JSON-serializable format
            if isinstance(result, list):
                output_data = [
                    item.__dict__ if hasattr(item, "__dict__") else item for item in result
                ]
            else:
                output_data = result

            with open(args.output, "w") as f:
                json.dump(output_data, f, indent=2, default=str)
            print(f"Saved stage output to {args.output}")

        print(f"Stage '{args.stage}' completed successfully")
        return 0

    except Exception as e:
        print(f"Stage '{args.stage}' failed: {e}", file=sys.stderr)
        return 1


def generate_config(args):
    """Generate a sample configuration file."""
    config = PipelineConfig()

    if args.full:
        # Add example customizations for full config
        config.load.category_actions.update(
            {
                "Custom Category": ["apply_label", "star"],
            }
        )

    # Save to file
    config.to_yaml(args.output)
    print(f"Generated configuration file: {args.output}")

    # Print usage instructions
    print("\nEdit the configuration file to customize:")
    print("  - Data source (Gmail or database)")
    print("  - Gmail query for fetching emails")
    print("  - LLM service (OpenAI or Ollama)")
    print("  - Email categories")
    print("  - Actions per category")
    print("  - Database and metrics settings")

    return 0


def validate_config(args):
    """Check a config file for 'label'. Exit 0 if valid; an invalid file raises
    misty_config.ConfigError, which main() reports with exit 2."""
    config = load_label_file(args.config).pipeline
    t = config.transform
    print(f"✓ Configuration file is valid: {args.config or default_config_dir()}")
    print("\nConfiguration summary:")
    print(f"  lieer Maildir: {config.extract.lieer_maildir}")
    print(f"  LLM: {t.llm_service} (model: {t.model})")
    print(f"  Categories: {', '.join(t.categories)}")
    print(f"  Sender rules: {len(t.sender_rules)}")
    return 0


def show_metrics(args):
    """Show metrics from the last run."""
    import json

    metrics_path = Path(args.file)

    if not metrics_path.exists():
        print(f"Metrics file not found: {args.file}", file=sys.stderr)
        return 1

    try:
        with open(metrics_path) as f:
            metrics = json.load(f)

        print("=" * 60)
        print("PIPELINE METRICS")
        print("=" * 60)
        print(f"Run ID: {metrics.get('run_id', 'N/A')}")
        print(f"Start: {metrics.get('start_time', 'N/A')}")
        print(f"End: {metrics.get('end_time', 'N/A')}")

        if "summary" in metrics:
            summary = metrics["summary"]
            print("\nSummary:")
            print(f"  Total processed: {summary.get('total_processed', 0)}")
            print(f"  Successful: {summary.get('successful', 0)}")
            print(f"  Failed: {summary.get('failed', 0)}")

            if "categories" in summary:
                print("\nCategories:")
                for category, count in summary["categories"].items():
                    print(f"  {category}: {count}")

            if "actions" in summary:
                print("\nActions:")
                for action, count in summary["actions"].items():
                    print(f"  {action}: {count}")

        if "pipeline_metrics" in metrics:
            print("\nPipeline Metrics:")
            for key, value in metrics["pipeline_metrics"].items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.2f}")
                else:
                    print(f"  {key}: {value}")

        print("=" * 60)
        return 0

    except Exception as e:
        print(f"Failed to read metrics: {e}", file=sys.stderr)
        return 1


def label(args):
    """'label': the notmuch path. Writes the tags; --dry-run only prints them.

    Returns 0 when every message got its tags, 1 when the run finished but some
    messages could not be classified (left untagged for the next run). A run
    that cannot do its job (bad config, notmuch failing, too many failures in a
    row) raises a CLIError, which main() reports with exit 2.
    """
    loaded = load_label_file(args.config)
    # The LLM logs go to this config's paths:, not the CONFIG_FILE env var's.
    failures = label_module.run(
        loaded.pipeline, args.limit, sys.stdout, dry_run=args.dry_run, paths=loaded.paths,
        backend=args.backend,
    )
    if failures:
        _log.error(f"label: {failures} message(s) could not be classified")
        return 1
    return 0


def review_senders(args):
    """List senders not yet covered by sender_rules, as pasteable rule candidates (YAML).

    Groups cached email metadata by a `rule` key: an individual address for senders on a
    personal domain, otherwise the registered domain. Senders already covered by a
    sender_rules entry (by address or domain) are omitted.
    """
    config = PipelineConfig.from_yaml(args.config) if args.config else PipelineConfig.from_env()
    # sender_rules keys mix full addresses (recruiter@gmail.com) and bare domains
    # (substack.com); a sender is already covered if either its address or domain has a rule.
    rule_keys = set(config.transform.sender_rules.keys())
    known_addresses = {k for k in rule_keys if "@" in k}
    known_domains = rule_keys - known_addresses
    # On personal/freemail domains every sender is a different person, so grouping by domain
    # is useless; break those out per individual address (the pasteable sender_rule key).
    personal_domains = set(config.transform.personal_domains)

    path_config = PathConfig(config_file=args.config)
    db = EmailDatabase(database_file=str(path_config.database_file))

    rows = db.get_all_email_metadata()
    flat = [
        {
            "domain": _extract_domain(sender),
            "address": extract_address(sender),
            "subject": subject or "",
            "headers": json.loads(headers_json) if headers_json else {},
            "has_unsubscribe": bool(has_unsubscribe),
        }
        for _, subject, sender, headers_json, has_unsubscribe in rows
        if sender
    ]
    filtered = [
        r for r in flat
        if r["domain"]
        and r["domain"] not in known_domains
        and r["address"] not in known_addresses
    ]

    # The rule key is exactly what you'd paste into sender_rules: an address for personal
    # domains (when parseable), otherwise the domain.
    for r in filtered:
        r["rule"] = r["address"] if (r["domain"] in personal_domains and r["address"]) else r["domain"]

    grouped = pydash.group_by(filtered, "rule")
    # Full per-email list per group (no cap): recruiters and the like are told apart by their
    # distinct subjects, so the whole list is the signal.
    result = [
        {
            "rule": rule,
            "count": len(items),
            "samples": [
                {
                    "subject": i["subject"],
                    "headers": i["headers"],
                    "has_unsubscribe": i["has_unsubscribe"],
                }
                for i in items
            ],
        }
        for rule, items in sorted(grouped.items(), key=lambda x: -len(x[1]))
    ]

    print(yaml.dump(result, default_flow_style=False, sort_keys=False, allow_unicode=True))
    db.close()
    return 0


# The commands of the notmuch path: they raise CLIError (or a
# misty_config.ConfigError) and main() turns it into stderr and exit 2. The old
# run/run-stage commands keep their own handling until the cutover.
CLI_ERROR_COMMANDS = {
    "label": label,
    "validate-config": validate_config,
}

RUN_LOG_RETENTION_DAYS = 14


def _resolve_run_log_path(config_path):
    """Resolve this run's log file path, pruning logs past the retention window first.

    Backs the per-run file handler set up in main() for the `run` command, so a
    scheduled run (which gets no stdout/stderr of its own from launch-labeler)
    still leaves a diagnosable trail. The log directory comes from config
    (paths.pipeline_log_dir); naming the new file and pruning old ones are plain
    Python rather than shell `date`/`find -delete`.
    """
    log_dir = PathConfig(config_file=config_path).pipeline_log_dir

    cutoff = datetime.now() - timedelta(days=RUN_LOG_RETENTION_DAYS)
    for old_log in log_dir.glob("pipeline-*.log"):
        if datetime.fromtimestamp(old_log.stat().st_mtime) < cutoff:
            old_log.unlink()

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return log_dir / f"pipeline-{timestamp}.log"


def main() -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    # Set up logging. `run` additionally logs to a per-run file (see
    # _resolve_run_log_path) — it's the command bin/launch-labeler schedules via
    # Shortcuts, which gets no stdout/stderr of its own to diagnose a crash from.
    log_file = None
    if args.command == "run" and getattr(args, "config", None):
        log_file = _resolve_run_log_path(args.config)
    if hasattr(args, "verbose"):
        setup_logging(args.verbose, log_file=log_file)

    # Execute command
    if args.command == "run":
        try:
            return run_pipeline(args)
        except Exception:
            logging.critical("Pipeline run crashed", exc_info=True)
            return 1
    elif args.command == "run-stage":
        return run_stage(args)
    elif args.command == "generate-config":
        return generate_config(args)
    elif args.command in CLI_ERROR_COMMANDS:
        try:
            return CLI_ERROR_COMMANDS[args.command](args)
        except (CLIError, misty_config.ConfigError) as e:
            print(f"{args.command}: error: {e}", file=sys.stderr)
            return 2
    elif args.command == "show-metrics":
        return show_metrics(args)
    elif args.command == "review-senders":
        return review_senders(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
