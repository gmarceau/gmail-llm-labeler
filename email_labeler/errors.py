"""The error base of the command-line tools.

A CLIError means the command could not do its job: a bad config, notmuch
missing or failing, a run stopped after too many failures. Commands raise it;
the entry point (pipeline/cli.py main) prints it to stderr and exits 2.
"""


class CLIError(Exception):
    """A domain error the entry point reports as one line on stderr, exit 2."""
