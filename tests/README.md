# Tests

Tests pin what can be seen from outside: a message goes in, tags come out.
They use the real `notmuch` program wherever it can run. Only two things are
faked: the LLM server, and failures that are hard to cause (notmuch missing,
notmuch failing).

No test touches real mail, the real notmuch database, a real API key or the
network.

## Run the tests

Run from the repo root.

```bash
venv/bin/python -m pytest
```

Runs everything except the live tests. Today: 484 passed, in about 30
seconds. `task test` runs the same command, and `task check` runs ruff and
`mypy --strict` first.

One file, or tests by name:

```bash
venv/bin/python -m pytest tests/test_tag_lines.py
venv/bin/python -m pytest -k cold_outreach
```

## The five layers

Cheapest first. A behavior is tested at the lowest layer that can show it.

| # | Layer | What it checks | Files |
|---|-------|----------------|-------|
| 1 | Unit | Pure logic, no I/O: sender rules, headers, escalation, answer parsing, tag lines, config checks | `test_classify.py`, `test_headers.py`, `test_tag_lines.py`, `test_label_config.py`, `test_default_config.py`, `test_llm_service.py`, `test_llm_log.py` |
| 2 | Backend contract | One set of tests run against both LLM backends, each talking to the fake LLM server | `test_backend_contract.py`, `test_llm_backend.py` |
| 3 | notmuch | Code that runs the real `notmuch` on the throwaway database | `test_notmuch_mail.py` |
| 4 | End to end | The command line on the throwaway database and the fake LLM server | `test_label_dry_run.py`, `test_label_apply.py`, `test_label_idempotence.py`, `test_label_abort.py`, `test_on_demand_backend.py`, `test_review_senders.py`, `test_cli.py` |
| 5 | Live | Real mail or a real LLM, run only when the user starts it | none yet |

Beside the layers, some tests guard the repo itself: `test_harness.py` and
`test_live_data_guard.py` test the fixtures below, `test_golden_record.py`
tests the golden record, and `test_repo_hygiene.py`, `test_no_gmail_api.py`
and `test_no_direct_openai.py` check that nothing unused came back.

## Markers

Both are declared in `pytest.ini`.

**`notmuch`**: the test needs the `notmuch` program. Without it the test is
skipped, not failed.

```bash
venv/bin/python -m pytest -m notmuch
venv/bin/python -m pytest -m "not notmuch and not live"
```

Today the first gives 71 passed and the second 413 passed.

**`live`**: the test uses real mail or a real LLM. `pytest.ini` leaves these
out of every default run (`-m "not live"`), and the network guard is off for
them.

```bash
venv/bin/python -m pytest -m live
```

There is no live test yet, so this selects nothing and pytest exits with
code 5.

A `-m` on the command line replaces the one in `pytest.ini`. So
`-m "not notmuch"` alone would also select live tests: write
`-m "not notmuch and not live"`.

## Fixtures

The fixtures are in `conftest.py`; the code behind them is in `helpers/`.

- **`notmuch_db`**: a throwaway notmuch database built under pytest's
  `tmp_path` (`helpers/corpus.py`). It holds 9 made-up messages, one per
  case: personal mail, a recruiter, a message that is already tagged, a
  known sender, bulk mail, a receipt, one message with two files, a file
  with an odd name, and one message outside lieer's Maildir that must never
  be tagged. The fixture points `NOTMUCH_CONFIG` at it and fails unless
  notmuch's database path is under `tmp_path`.
- **`fake_llm`**: a fake LLM server on `127.0.0.1` (`helpers/fake_llm.py`).
  It answers ollama's `/api/chat` and OpenRouter's `/v1/chat/completions`.
  A test scripts the answers with `fake_llm.script([...])` or
  `fake_llm.answer_by(fn)`, and reads what was asked in `fake_llm.requests`.
- **`ollama`**: `fake_llm` in the place of ollama, with the answers of the
  golden record.
- **`config_file`**: the golden config, set to the throwaway database.
- **`dummy_key_file`**: a made-up API key in a file. Tests search logs and
  errors for it to prove the key does not leak.

Three guards run for every test: `block_network` refuses any connection that
does not go to this machine, `no_live_data_access` fails a test that opens a
file under `~/.local/share/gmail-llm-labeler`, and `isolate_llm_logs` sends
the LLM logs to `tmp_path`.

## Golden files

`tests/golden/` holds recorded answers that tests compare against.

- `decisions.json`: for each of the 9 messages, the category, where it came
  from (`rule`, `llm` or `escalated`) and the actions. It is a fixed record,
  made before the rewrite: `label` must reproduce it.
- `label_config.yaml`: the config those decisions were made with.
- `dry_run.txt`: the output of `label --dry-run`.
- `review_senders.txt`: the output of `review-senders`.
- `review_senders.yaml`: the output of `review-senders --verbose`.

A failing golden test means the behavior changed. The normal fix is in the
code. Rewrite the output files only when the change is wanted:

```bash
UPDATE_GOLDEN=1 venv/bin/python -m pytest tests/test_label_dry_run.py tests/test_review_senders.py
git diff tests/golden/
```

With no change in behavior the second command prints nothing. Otherwise read
the diff line by line, and say in the commit message why each line changed.
