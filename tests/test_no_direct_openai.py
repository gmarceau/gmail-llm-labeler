"""The direct OpenAI service is gone: the LLM is ollama, or openrouter on demand.

The openai package stays, as the client of the openrouter backend
(OpenRouter speaks the OpenAI API); nothing else in the package uses it, and
no environment variable carries an OpenAI key.
"""

import ast
import inspect
from pathlib import Path

import pytest

from email_labeler.llm_service import LLMService

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "email_labeler"

CATEGORIES = ["Work", "Other"]


def _imported_roots(path: Path) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_only_the_openrouter_backend_imports_the_openai_package() -> None:
    importers = sorted(p.name for p in PACKAGE.glob("*.py") if "openai" in _imported_roots(p))
    assert importers == ["openrouter_backend.py"]


def test_no_module_reads_an_openai_key_from_the_environment() -> None:
    offenders = sorted(p.name for p in PACKAGE.glob("*.py") if "OPENAI_API_KEY" in p.read_text())
    assert offenders == []


def test_llm_service_takes_no_sdk_client_and_no_lazy_init() -> None:
    params = set(inspect.signature(LLMService).parameters)
    assert params & {"llm_client", "lazy_init"} == set()


@pytest.mark.parametrize("name", ["openai", "OpenAI"])
def test_openai_is_not_a_service(name: str) -> None:
    with pytest.raises(ValueError, match=r"expected one of \['ollama'\]"):
        LLMService(categories=CATEGORIES, service=name)


def test_the_default_service_is_ollama() -> None:
    service = LLMService(categories=CATEGORIES)
    assert (service.service, service.model) == ("ollama", "llama3.1")
