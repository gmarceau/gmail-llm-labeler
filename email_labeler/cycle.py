"""The parts of a 'label' run around the classifying: the cycle lock, and gmi
(lieer) to sync with Gmail before and push the new tags after.

The lock is a directory at a fixed path under $HOME, not under TMPDIR: a run
started by Shortcuts or launchd gets a different TMPDIR than one started from
a terminal, and both must see the same lock. The directory holds the PID of
the run that took it. A lock whose run is gone (killed, or the Mac restarted)
is taken over.
"""

import os
from contextlib import contextmanager
from typing import Iterator

from plumbum import local
from plumbum.commands.processes import CommandNotFound
from plumbum.path import LocalPath

from .errors import CLIError
from .notmuch_mail import check_lieer_maildir, notmuch_root

LOCK_NAME = "cycle.lock"


class GmiError(CLIError, RuntimeError):
    """gmi is missing or failed."""


def state_dir() -> LocalPath:
    """~/.local/state/gmail-llm-labeler, from the HOME that plumbum sees."""
    return local.path("~") / ".local" / "state" / "gmail-llm-labeler"


def lock_path() -> LocalPath:
    return state_dir() / LOCK_NAME


def _take(lock: LocalPath) -> bool:
    try:
        os.mkdir(lock)
    except FileExistsError:
        return False
    (lock / "pid").write(f"{os.getpid()}\n")
    return True


def _holder_is_gone(lock: LocalPath) -> bool:
    """True when the lock names a PID that no longer runs. A lock with no PID
    yet is being taken by another run right now: not gone."""
    try:
        pid = int((lock / "pid").read().strip())
    except (FileNotFoundError, ValueError):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # it runs, as another user
        return False
    return False


@contextmanager
def cycle_lock() -> Iterator[bool]:
    """Take the cycle lock for the with block; yield False, holding nothing,
    when another run holds it."""
    lock = lock_path()
    lock.parent.mkdir()
    taken = _take(lock)
    if not taken and _holder_is_gone(lock):
        lock.delete()
        taken = _take(lock)
    if not taken:
        yield False
        return
    try:
        yield True
    finally:
        lock.delete()


def gmi_repo(lieer_maildir: str) -> LocalPath:
    """lieer's repo: the parent of its Maildir, under notmuch's database.path."""
    return (notmuch_root() / check_lieer_maildir(lieer_maildir)).dirname


def gmi(command: str, repo: LocalPath) -> None:
    """Run 'gmi <command> -C <repo>', its output going straight to ours.
    Raises GmiError when gmi is missing or fails."""
    try:
        cmd = local["gmi"][command, "-C", str(repo)]
    except CommandNotFound:
        raise GmiError("gmi not found on PATH") from None
    code, _, _ = cmd.run(retcode=None, stdin=None, stdout=None, stderr=None)
    if code != 0:
        raise GmiError(f"gmi {command} failed (exit {code})")
