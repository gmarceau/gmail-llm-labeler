"""The model eval (bead gmail-llm-labeler-338): score a model against the
category tags mail already carries.

The scoring is pure and tested on synthetic results. The command is tested end
to end on the throwaway notmuch database with the fake ollama server: it must
print the report, write the LLM log where --log-dir says, and change no tag.
"""

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from email_labeler import model_eval
from email_labeler.model_eval import Result, ground_truth, percentile, render, score
from tests.helpers.corpus import CORPUS, NotmuchCorpus
from tests.helpers.fake_llm import FakeLLMServer, FakeReply

CATEGORIES = ("transaction", "newsletter", "marketing", "cold-outreach", "main")


def result(
    truth: str,
    predicted: str | None,
    source: str,
    latencies: tuple[float, ...] = (),
    failure: str | None = None,
    message_id: str = "m@example.test",
) -> Result:
    return Result(
        message_id=message_id,
        subject="a subject",
        truth=truth,
        predicted=predicted,
        source=source,
        latencies=latencies,
        failure=failure,
    )


# ------------------------------------------------------------------ ground truth


def test_ground_truth_is_the_category_tag() -> None:
    assert ground_truth("a@x", {"inbox", "unread", "marketing"}, CATEGORIES, {}) == "marketing"


def test_ground_truth_correction_wins_over_the_tag() -> None:
    corrections = {"a@x": "cold-outreach"}
    assert ground_truth("a@x", {"inbox", "main"}, CATEGORIES, corrections) == "cold-outreach"


def test_ground_truth_without_category_tag_is_empty() -> None:
    assert ground_truth("a@x", {"inbox"}, CATEGORIES, {}) == ""


def test_ground_truth_with_two_category_tags_joins_them() -> None:
    assert ground_truth("a@x", {"main", "marketing"}, CATEGORIES, {}) == "main+marketing"


# ------------------------------------------------------------------ scoring


def test_score_counts_overall_headline_and_sources() -> None:
    results = [
        result("newsletter", "newsletter", "rule"),
        result("main", "newsletter", "rule"),
        result("main", "main", "llm", (1.0,)),
        result("marketing", "newsletter", "llm", (2.0,)),
        result("cold-outreach", "cold-outreach", "escalated", (1.0, 3.0)),
        result("transaction", None, "failed", (4.0,), failure="parse"),
    ]
    report = score(results)
    assert (report.overall.correct, report.overall.total) == (3, 6)
    # The headline leaves the rule hits out: they do not test the model.
    assert (report.model.correct, report.model.total) == (2, 4)
    assert {s: (v.correct, v.total) for s, v in report.by_source.items()} == {
        "rule": (1, 2),
        "llm": (1, 2),
        "escalated": (1, 1),
        "failed": (0, 1),
    }


def test_score_per_category_is_by_truth_and_model_only() -> None:
    results = [
        result("main", "main", "rule"),
        result("main", "main", "llm", (1.0,)),
        result("main", "cold-outreach", "llm", (1.0,)),
        result("marketing", "marketing", "escalated", (1.0, 1.0)),
    ]
    report = score(results)
    assert {c: (v.correct, v.total) for c, v in report.by_category.items()} == {
        "main": (1, 2),
        "marketing": (1, 1),
    }


def test_score_counts_failures_by_kind() -> None:
    results = [
        result("main", None, "failed", (1.0,), failure="parse"),
        result("main", None, "failed", (1.0,), failure="parse"),
        result("main", None, "failed", (45.0,), failure="timeout"),
    ]
    assert dict(score(results).failures) == {"parse": 2, "timeout": 1}


def test_score_latency_is_per_call_and_keeps_the_first_apart() -> None:
    results = [result("main", "main", "llm", (float(n),)) for n in range(1, 21)]
    report = score(results)
    assert report.calls == 20
    assert report.first_call == 1.0
    assert report.p50 == 10.0
    assert report.p95 == 19.0
    assert report.max_call == 20.0


def test_score_with_no_llm_call_has_no_latency() -> None:
    report = score([result("main", "main", "rule")])
    assert report.calls == 0
    assert report.p50 is None and report.p95 is None and report.first_call is None


def test_score_lists_differences_wrong_and_failed_only() -> None:
    right = result("main", "main", "llm", (1.0,), message_id="right@x")
    wrong = result("main", "marketing", "llm", (1.0,), message_id="wrong@x")
    failed = result("main", None, "failed", (1.0,), failure="parse", message_id="failed@x")
    report = score([right, wrong, failed])
    assert [r.message_id for r in report.differences] == ["wrong@x", "failed@x"]


def test_percentile_is_nearest_rank() -> None:
    values = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert percentile(values, 0.5) == 3.0
    assert percentile(values, 0.95) == 5.0
    assert percentile([7.0], 0.95) == 7.0


def test_render_names_the_headline_and_each_difference() -> None:
    results = [
        result("main", "main", "llm", (1.5,)),
        result("marketing", "newsletter", "llm", (2.5,), message_id="wrong@x"),
    ]
    text = render(score(results), model="some-model:7b")
    assert "some-model:7b" in text
    assert "model (llm+escalated+failed): 1/2 = 50.0%" in text
    assert "marketing -> newsletter (llm) a subject [id:wrong@x]" in text
    assert "p50 1.50s" in text


# ------------------------------------------------------------------ end to end

# The category each message's truth tag says, set in the throwaway database
# before the run. cold_outreach is tagged main (a stale tag) and corrected.
TRUTH_TAGS = {
    "personal": "main",
    "cold_outreach": "main",
    "tab_routed": "newsletter",  # the fake LLM says marketing: a difference
    "transaction": "transaction",
    "sender_rule": "newsletter",
}

# What the fake ollama answers, by message; cold_outreach answers main on the
# header-only pass, which escalates, then cold-outreach with the body head.
ANSWERS: Dict[str, Any] = {
    "personal": "main",
    "tab_routed": "marketing",
    "transaction": FakeReply(content="this is not JSON"),
    "already_categorized": "newsletter",
}


def answer(request_json: Dict[str, Any]) -> Any:
    user = next(m["content"] for m in request_json["messages"] if m["role"] == "user")
    key = next(k for k, m in CORPUS.items() if f"From: {m.sender}\n" in user)
    if key == "cold_outreach":
        body_shown = CORPUS[key].body.strip().splitlines()[0] in user
        return "cold-outreach" if body_shown else "main"
    return ANSWERS[key]


@pytest.fixture
def eval_ollama(fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch) -> FakeLLMServer:
    import email_labeler.ollama_backend as ollama_backend_module

    monkeypatch.setattr(ollama_backend_module, "OLLAMA_BASE_URL", fake_llm.ollama_base_url)
    fake_llm.answer_by(answer)
    return fake_llm


@pytest.mark.notmuch
def test_eval_scores_the_corpus_and_writes_no_tag(
    notmuch_db: NotmuchCorpus,
    eval_ollama: FakeLLMServer,
    config_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for key, tag in TRUTH_TAGS.items():
        notmuch_db.run("tag", f"+{tag}", "--", f"id:{CORPUS[key].message_id}")
    corrections = tmp_path / "corrections.yaml"
    corrections.write_text(f'"{CORPUS["cold_outreach"].message_id}": cold-outreach\n')
    log_dir = tmp_path / "eval-logs"
    results_file = tmp_path / "results.jsonl"
    before = notmuch_db.run("dump")

    code = model_eval.main([
        "--config", str(config_file),
        "--model", "candidate:8b",
        "--log-dir", str(log_dir),
        "--corrections", str(corrections),
        "--results", str(results_file),
    ])
    out = capsys.readouterr().out

    assert code == 0
    assert notmuch_db.run("dump") == before
    # 6 messages: the 5 tagged above and already_categorized (newsletter).
    assert "messages: 6" in out
    assert "model (llm+escalated+failed): 3/5 = 60.0%" in out
    assert "overall: 4/6" in out
    assert "parse: 1" in out
    assert "newsletter -> marketing (llm) 48-hour sale: 30% off everything" in out
    assert all(r["json"]["model"] == "candidate:8b" for r in eval_ollama.requests)
    assert (log_dir / "llm_interactions.json").exists()
    rows = [json.loads(line) for line in results_file.read_text().splitlines()]
    assert len(rows) == 6
    assert {r["source"] for r in rows} == {"rule", "llm", "escalated", "failed"}


@pytest.mark.notmuch
def test_eval_sends_think_when_asked(
    notmuch_db: NotmuchCorpus,
    eval_ollama: FakeLLMServer,
    config_file: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    notmuch_db.run("tag", "+main", "--", f"id:{CORPUS['personal'].message_id}")
    code = model_eval.main([
        "--config", str(config_file), "--log-dir", str(tmp_path / "logs"), "--think", "low",
        "--query", f"id:{CORPUS['personal'].message_id}",
    ])
    assert code == 0
    assert [r["json"]["think"] for r in eval_ollama.requests] == ["low"]


def test_eval_requires_a_log_dir(config_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = model_eval.main(["--config", str(config_file)])
    assert code != 0
