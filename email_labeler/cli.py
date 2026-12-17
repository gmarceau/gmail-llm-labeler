"""gmail-llm: the command line.

    gmail-llm label [--dry-run]   classify mail from notmuch and write the tags
    gmail-llm review-senders      senders no sender rule covers yet, as YAML
    gmail-llm validate-config     check a config file for 'label'
    gmail-llm llm-log             read the LLM interaction and error logs

A command that cannot do its job raises a CLIError or a
misty_config.ConfigError; main() prints it to stderr and exits 2.
"""

import argparse
import logging
import sys
from typing import Callable, Dict, List, Optional

import misty_config

from . import label as label_module
from . import llm_log
from . import review_senders as review_senders_module
from .errors import CLIError
from .label_config import default_config_dir, load_label_file

_log = logging.getLogger(__name__)


def setup_logging(verbosity: int) -> None:
    """Log to stderr. Default: warnings, plus label's own INFO lines (how
    many messages were selected); -v: every INFO line; -vv: DEBUG."""
    levels = [logging.WARNING, logging.INFO, logging.DEBUG]
    level = levels[min(verbosity, len(levels) - 1)]
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger().setLevel(level)
    if verbosity == 0:
        logging.getLogger(label_module.__name__).setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def create_parser() -> argparse.ArgumentParser:
    """The argument parser of gmail-llm."""
    parser = argparse.ArgumentParser(
        prog="gmail-llm",
        description="Label Gmail mail (read through lieer and notmuch) with an LLM",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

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
        "--config", "-c", type=str, default=None,
        help="The 'label' config file, for lieer_maildir, notmuch_query and the existing "
        "sender_rules (default: the config/ directory)",
    )
    review_parser.add_argument(
        "--since", default=review_senders_module.DEFAULT_SINCE,
        help="Read mail received since this notmuch date: 4weeks (default), 30d, 2026-12-01",
    )

    validate_parser = subparsers.add_parser(
        "validate-config", help="Check a config file for 'label'"
    )
    validate_parser.add_argument(
        "config", type=str, nargs="?",
        help="Configuration file to validate (default: config/default.yml + config/local.yml)",
    )

    # Listed for --help only: main() hands everything after "llm-log" to
    # llm_log.main, which has its own parser.
    subparsers.add_parser(
        "llm-log", help="Read the LLM interaction and error logs (gmail-llm llm-log --help)"
    )

    return parser


def label(args: argparse.Namespace) -> int:
    """'label': the notmuch path. Writes the tags; --dry-run only prints them.

    Returns 0 when every message got its tags, 1 when the run finished but some
    messages could not be classified (left untagged for the next run). A run
    that cannot do its job (bad config, notmuch failing, too many failures in a
    row) raises a CLIError, which main() reports with exit 2.
    """
    loaded = load_label_file(args.config)
    failures = label_module.run(
        loaded.pipeline, args.limit, sys.stdout, dry_run=args.dry_run, paths=loaded.paths,
        backend=args.backend,
    )
    if failures:
        _log.error(f"label: {failures} message(s) could not be classified")
        return 1
    return 0


def review_senders(args: argparse.Namespace) -> int:
    """'review-senders': the senders no sender rule covers yet, read from notmuch
    (review_senders.py). A bad --since, a bad config or notmuch failing raises,
    and main() reports it with exit 2."""
    loaded = load_label_file(args.config)
    review_senders_module.run(loaded.pipeline, args.since, sys.stdout)
    return 0


def validate_config(args: argparse.Namespace) -> int:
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


COMMANDS: Dict[str, Callable[[argparse.Namespace], int]] = {
    "label": label,
    "review-senders": review_senders,
    "validate-config": validate_config,
}


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point of gmail-llm."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["llm-log"]:
        return _report_errors("llm-log", lambda: llm_log.main(argv[1:]))
    parser = create_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1
    if hasattr(args, "verbose"):
        setup_logging(args.verbose)
    return _report_errors(args.command, lambda: COMMANDS[args.command](args))


def _report_errors(command: str, run: Callable[[], int]) -> int:
    """run(), with a CLIError or a config error printed to stderr as exit 2."""
    try:
        return run()
    except (CLIError, misty_config.ConfigError) as e:
        print(f"{command}: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
