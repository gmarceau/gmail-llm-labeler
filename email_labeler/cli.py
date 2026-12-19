"""gmail-llm: the command line.

    gmail-llm label [--dry-run]   gmi sync, classify mail from notmuch, write the
                                  tags, gmi push (--dry-run: classify and print only)
    gmail-llm review-senders      senders no sender rule covers yet, as rule lines
    gmail-llm validate-config     check a config file for 'label'
    gmail-llm llm-log             read the LLM interaction and error logs

A command that cannot do its job raises a CLIError or a
misty_config.ConfigError; main() prints it to stderr and exits 2.
"""

import logging
import sys
from typing import List

import misty_config
from plumbum import cli

from . import cycle, llm_log
from . import label as label_module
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


class GmailLLM(cli.Application):
    """gmail-llm: the top command. It only dispatches to a subcommand."""

    PROGNAME = "gmail-llm"
    DESCRIPTION = "Label Gmail mail (read through lieer and notmuch) with an LLM"

    def main(self, *args: str) -> int:
        if args:
            print(f"gmail-llm: error: unknown command {args[0]!r}", file=sys.stderr)
            return 2
        if not self.nested_command:
            self.help()
            return 1
        return 0


@GmailLLM.subcommand("label")
class Label(cli.Application):
    """The cycle: gmi sync, classify mail from notmuch, write the tags (notmuch
    tag --batch), gmi push. With --dry-run: classify and print only, no gmi.

    A run without --dry-run first takes the cycle lock (cycle.py); when another
    run holds it, it exits 0 at once and does nothing. When some messages could
    not be classified it still pushes the tags it wrote, then exits 1.

    Exits 0 when every message got its tags, 1 when the run finished but some
    messages could not be classified (left untagged for the next run). A run
    that cannot do its job (bad config, notmuch failing, too many failures in a
    row, gmi failing) raises a CLIError, which main() reports with exit 2; a
    failed step stops the run, so no push follows it.
    """

    DESCRIPTION = "gmi sync, classify mail from notmuch, write the tags, gmi push"

    config = cli.SwitchAttr(
        ["-c", "--config"], str, default=None,
        help="Configuration YAML file, read alone "
        "(default: config/default.yml + config/local.yml)",
    )
    dry_run = cli.Flag("--dry-run", help="Print the tag lines; write no tag; run no gmi")
    limit = cli.SwitchAttr("--limit", int, default=None,
                           help="Classify at most this many messages")
    backend = cli.SwitchAttr(
        "--backend", cli.Set(*label_module.BACKENDS, case_sensitive=True), default="ollama",
        help="The LLM to ask. openrouter is a paid remote service: "
        "it runs only when this switch names it, never from the config",
    )
    verbose = cli.CountOf(["-v", "--verbose"],
                          help="Increase verbosity (-v for INFO, -vv for DEBUG)")

    def main(self) -> int:
        backend = self.backend
        assert isinstance(backend, str)  # cli.Set is typed str | list[str]; it gives one str
        setup_logging(self.verbose)
        loaded = load_label_file(self.config)
        if self.dry_run:
            failures = label_module.run(
                loaded.pipeline, self.limit, sys.stdout, dry_run=True, paths=loaded.paths,
                backend=backend,
            )
        else:
            with cycle.cycle_lock() as taken:
                if not taken:
                    print(f"label: another run holds {cycle.lock_path()}; nothing to do",
                          file=sys.stderr)
                    return 0
                repo = cycle.gmi_repo(loaded.pipeline.extract.lieer_maildir)
                cycle.gmi("sync", repo)
                failures = label_module.run(
                    loaded.pipeline, self.limit, sys.stdout, dry_run=False, paths=loaded.paths,
                    backend=backend,
                )
                sys.stdout.flush()  # gmi writes to the same terminal, unbuffered
                cycle.gmi("push", repo)
        if failures:
            _log.error(f"label: {failures} message(s) could not be classified")
            return 1
        return 0


@GmailLLM.subcommand("review-senders")
class ReviewSenders(cli.Application):
    """List senders not yet covered by sender_rules, as rule lines to paste.

    Default: a summary line, then 'key: category  # agreement · subjects'
    lines grouped by suggested category, then the unsure senders commented
    out, then the rules whose recent mail disagrees (report only).
    --verbose: the full YAML list. --write: then append the confident
    suggestions to the sender_rules_file (the review: config block says which).
    Reads notmuch (review_senders.py). A bad --since or --min-count, a bad
    config, notmuch failing or a --write that cannot write exits 2.
    """

    DESCRIPTION = (
        "List senders not yet covered by sender_rules, as rule lines to paste under "
        "sender_rules: (--verbose: every subject and its headers)"
    )

    config = cli.SwitchAttr(
        ["-c", "--config"], str, default=None,
        help="The 'label' config file, for lieer_maildir, notmuch_query and the existing "
        "sender_rules (default: the config/ directory)",
    )
    since = cli.SwitchAttr(
        "--since", str, default=review_senders_module.DEFAULT_SINCE,
        help="Read mail received since this notmuch date: 4weeks, 30d, 2026-12-01",
    )
    min_count = cli.SwitchAttr(
        "--min-count", cli.Range(1, 1_000_000), default=1,
        help="Hide senders with fewer messages than this in the window",
    )
    verbose = cli.Flag(
        "--verbose",
        help="Print the full YAML list instead: every subject, its headers, has_unsubscribe, "
        "the category split",
    )
    write = cli.Flag(
        "--write",
        help="Then append the confident suggestions (review.write_min_agreement, "
        "review.write_min_messages) to the sender_rules_file, as a dated batch; "
        "writes <file>.bak and prints the diff",
    )

    def main(self) -> int:
        loaded = load_label_file(self.config)
        review_senders_module.run(
            loaded, self.since, sys.stdout,
            min_count=self.min_count, verbose=self.verbose,
            write=self.write, config_path=self.config,
        )
        return 0


@GmailLLM.subcommand("validate-config")
class ValidateConfig(cli.Application):
    """Check a config file for 'label'.

    CONFIG is the file to check (default: config/default.yml + config/local.yml).
    Exits 0 if valid; an invalid file raises misty_config.ConfigError, which
    main() reports with exit 2.
    """

    DESCRIPTION = "Check a config file for 'label' (default: config/default.yml + config/local.yml)"

    def main(self, config: str = "") -> int:
        # plumbum reads the annotation as the argument's type: "" means no file.
        pipeline = load_label_file(config or None).pipeline
        t = pipeline.transform
        print(f"✓ Configuration file is valid: {config or default_config_dir()}")
        print("\nConfiguration summary:")
        print(f"  lieer Maildir: {pipeline.extract.lieer_maildir}")
        print(f"  LLM: {t.llm_service} (model: {t.model})")
        print(f"  Categories: {', '.join(t.categories)}")
        print(f"  Sender rules: {len(t.sender_rules)}")
        return 0


GmailLLM.subcommand("llm-log", llm_log.LlmLog)


def main(argv: List[str] | None = None) -> int:
    """Entry point of gmail-llm: runs GmailLLM and returns its exit code. A
    CLIError or a config error is printed to stderr as exit 2."""
    argv = sys.argv[1:] if argv is None else argv
    command = argv[0] if argv else "gmail-llm"
    try:
        _, code = GmailLLM.run(["gmail-llm", *argv], exit=False)
        return code
    except (CLIError, misty_config.ConfigError) as e:
        print(f"{command}: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
