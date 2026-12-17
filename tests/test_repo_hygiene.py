"""The packaging and test config describe only what the code still uses.

Slice 5f: no dependency without an import, no extra nobody installs, no
pytest marker nobody sets, no coverage setup, one place (pyproject) that
builds the package, and one Python floor everywhere (the one misty-config needs).
"""

import ast
import configparser
import re
import sys
import tomllib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "email_labeler"

# Distribution name -> top-level module, where the two differ.
IMPORT_NAME = {"pyyaml": "yaml", "beautifulsoup4": "bs4", "misty-config": "misty_config"}

PYPROJECT: dict[str, Any] = tomllib.loads((ROOT / "pyproject.toml").read_text())


def _requirement_name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", requirement)
    assert match, requirement
    return match.group(0).lower()


def _imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_runtime_dependencies_are_exactly_the_third_party_imports() -> None:
    declared = {
        IMPORT_NAME.get(name, name.replace("-", "_"))
        for name in map(_requirement_name, PYPROJECT["project"]["dependencies"])
    }
    imported: set[str] = set()
    for path in PACKAGE.glob("*.py"):
        imported |= _imported_roots(path)
    third_party = imported - set(sys.stdlib_module_names) - {"email_labeler"}
    assert declared == third_party


def test_there_is_no_setup_py_and_no_extra_but_dev() -> None:
    assert not (ROOT / "setup.py").exists()
    assert set(PYPROJECT["project"]["optional-dependencies"]) == {"dev"}


def test_dev_extra_names_no_plugin_the_tests_do_not_use() -> None:
    dev = {_requirement_name(r) for r in PYPROJECT["project"]["optional-dependencies"]["dev"]}
    assert not dev & {"pytest-cov", "pytest-mock", "pytest-asyncio", "pre-commit"}


def _pytest_ini() -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(ROOT / "pytest.ini")
    return parser


def test_every_declared_pytest_marker_is_set_somewhere() -> None:
    lines = _pytest_ini()["pytest"]["markers"].strip().splitlines()
    declared = {line.split(":")[0].strip() for line in lines}
    tests_text = "".join(p.read_text() for p in (ROOT / "tests").rglob("*.py") if p != Path(__file__))
    unused = {m for m in declared if not re.search(rf"mark\.{m}\b|get_closest_marker\(\"{m}\"\)", tests_text)}
    assert unused == set()


def test_no_coverage_setup_is_left() -> None:
    texts = {
        "pytest.ini": (ROOT / "pytest.ini").read_text(),
        "pyproject.toml": (ROOT / "pyproject.toml").read_text(),
        ".github/workflows/ci.yml": (ROOT / ".github/workflows/ci.yml").read_text(),
        "Taskfile.yml": (ROOT / "Taskfile.yml").read_text(),
    }
    offenders = {
        name: sorted(set(re.findall(r"--no-cov|--cov\S*|\[tool\.coverage|pytest-cov|codecov|htmlcov", text)))
        for name, text in texts.items()
    }
    assert {name: found for name, found in offenders.items() if found} == {}
    # pytest.ini is the one pytest config: a pyproject block would be ignored.
    assert "tool.pytest" not in texts["pyproject.toml"]


def test_every_tool_targets_the_python_floor() -> None:
    assert PYPROJECT["project"]["requires-python"].startswith(">=3.12")
    classifiers = [c for c in PYPROJECT["project"]["classifiers"] if "Python :: 3." in c]
    assert classifiers == ["Programming Language :: Python :: 3.12"]
    assert PYPROJECT["tool"]["black"]["target-version"] == ["py312"]
    assert PYPROJECT["tool"]["ruff"]["target-version"] == "py312"
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert ci["jobs"]["test"]["strategy"]["matrix"]["python-version"] == ["3.12"]


def test_ollama_is_reached_over_http_not_through_a_package() -> None:
    """The 'ollama' extra installed a client nobody imports; ollama_backend
    speaks HTTP with httpx."""
    overrides = PYPROJECT["tool"]["mypy"].get("overrides", [])
    mypy_modules = [m for o in overrides for m in o["module"]]
    assert "ollama.*" not in mypy_modules
    assert "ollama" not in {_requirement_name(r) for r in PYPROJECT["project"]["dependencies"]}
