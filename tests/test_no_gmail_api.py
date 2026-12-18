"""The Gmail API and its google-* packages are gone: mail is read from notmuch
(through lieer's Maildir) and tagged with 'notmuch tag', never over HTTP."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "email_labeler"

# Top-level modules the Gmail client needed (httplib2 was only its transport).
GMAIL_API_MODULES = {"google", "googleapiclient", "google_auth_httplib2", "google_auth_oauthlib", "httplib2"}


def _imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_package_imports_no_gmail_api_module() -> None:
    offenders = {
        path.name: sorted(_imported_roots(path) & GMAIL_API_MODULES)
        for path in PACKAGE.glob("*.py")
        if _imported_roots(path) & GMAIL_API_MODULES
    }
    assert offenders == {}


def test_gmail_client_modules_are_gone() -> None:
    assert not (PACKAGE / "email_processor.py").exists()
    assert not (PACKAGE / "gmail_utils.py").exists()


def test_pyproject_names_no_google_package() -> None:
    """Neither a dependency nor a mypy override (an entry is a quoted string at the
    start of a line) names a google-* or httplib2 package."""
    text = (ROOT / "pyproject.toml").read_text()
    assert re.findall(r'^\s*"(?:google|httplib2)[^"]*"', text, re.MULTILINE | re.IGNORECASE) == []
