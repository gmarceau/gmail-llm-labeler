"""Keep the test suite out of the live data dir (~/.local/share/gmail-llm-labeler).

email_labeler.config resolves its default paths (DATABASE_FILE, the LLM logs,
the metrics file) at import time, under the live data dir, and EmailDatabase,
LLMService and MetricsTracker fall back to them when a test passes no path.
One such fallback (the golden test's ExtractStage) wrote synthetic rows into
the live database on every run. install() adds a Python audit hook that
refuses, for the whole pytest process, any open() / os.open() and any
sqlite3.connect() of a path under a protected root, raising
LiveDataAccessError. Code under test may catch and log that error, so each
refusal is also appended to `violations`; tests/conftest.py fails the test that
caused one.

Directory creation is not refused: PathConfig mkdirs its default dirs at
import with exist_ok, which changes nothing when they already exist.
"""

import os
import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

from email_labeler import config


class LiveDataAccessError(RuntimeError):
    """A test tried to open a file under the live data dir."""


violations: List[str] = []

_roots: Tuple[str, ...] = ()
_installed = False


def protected_roots() -> Tuple[str, ...]:
    """The default data dir, plus the dirs of the paths config resolved at import
    (they differ from it when CONFIG_FILE or a path env var points elsewhere)."""
    dirs = {config.get_default_data_dir()}
    for key in ("DATABASE_FILE", "LLM_LOG_FILE", "ERROR_LOG_FILE"):
        dirs.add(Path(getattr(config, key)).parent)
    return tuple(sorted({os.path.realpath(d) for d in dirs}))


def _as_path(target: Any) -> Optional[str]:
    if isinstance(target, int):  # an already-open file descriptor
        return None
    try:
        path = os.fsdecode(target)
    except TypeError:
        return None
    if path.startswith("file:"):  # sqlite URI form
        path = path[len("file:") :].split("?", 1)[0]
    if not path or path == ":memory:":
        return None
    return os.path.realpath(path)


def _is_protected(path: str) -> bool:
    return any(path == root or path.startswith(root + os.sep) for root in _roots)


def _hook(event: str, args: Tuple[Any, ...]) -> None:
    if event not in ("open", "sqlite3.connect") or not args:
        return
    path = _as_path(args[0])
    if path is not None and _is_protected(path):
        message = f"test tried to {event} {path}, under the live data dir"
        violations.append(message)
        raise LiveDataAccessError(message)


def install() -> None:
    """Add the audit hook once (audit hooks cannot be removed)."""
    global _roots, _installed
    if _installed:
        return
    _roots = protected_roots()
    sys.addaudithook(_hook)
    _installed = True
