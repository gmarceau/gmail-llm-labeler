"""Set an environment variable for one test, where the code under test reads it.

plumbum's local.env is a copy of os.environ taken at import time: a command run
with local["notmuch"] sees local.env, not os.environ, and local.which searches
local.env's PATH. monkeypatch.setenv alone would not reach it (and notmuch would
open the real database). setenv sets both, and monkeypatch undoes both.
"""

import pytest
from plumbum import local


def setenv(monkeypatch: pytest.MonkeyPatch, name: str, value: str | None) -> None:
    """Set name to value in os.environ and local.env; None removes it."""
    if value is None:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delitem(local.env, name, raising=False)  # type: ignore[arg-type]
    else:
        monkeypatch.setenv(name, value)
        monkeypatch.setitem(local.env, name, value)  # type: ignore[arg-type]


def set_local_env(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    """Set name in local.env only: for PATH and HOME, which the code must read
    through plumbum (local.which, local.path("~")). A test that sets only this
    fails if the code reads os.environ instead."""
    monkeypatch.setitem(local.env, name, value)  # type: ignore[arg-type]
