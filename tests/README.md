# Tests

## Testing the notmuch rewrite

The repo is being rewritten into a small tool: it reads mail through notmuch,
asks an LLM for a category, and writes tags back through notmuch. This part
describes how that work is tested. The section "Legacy pipeline tests" below
covers the old pipeline; it is removed at the cutover (bead
gmail-llm-labeler-9fs.2).

### The idea

Tests pin what can be seen from outside: a message goes in, tags come out.
They do not pin the order of internal calls.

The real `notmuch` binary is used wherever it can run. Only two things are
faked: what is remote (the LLM server) and what is hard to trigger (notmuch
missing, notmuch failing).

No test touches the real mail, the real notmuch database, a real API key or
the network.

### Run the tests

All commands run from the repo root.

```bash
venv/bin/python -m pytest --no-cov
```

Runs everything except the live tests. Today: 360 passed, in about 3 seconds.
Every step of the rewrite ends with this command green.

```bash
venv/bin/python -m pytest
```

The same run with coverage. It prints a coverage table and writes `htmlcov/`,
`coverage.xml` and `.coverage` (all git-ignored). `task test` runs this too;
pass paths with `task test CLI_ARGS=tests/test_harness.py`.

One file, one test, or tests by name:

```bash
venv/bin/python -m pytest --no-cov tests/test_harness.py
venv/bin/python -m pytest --no-cov tests/test_harness.py::test_dummy_key_file
venv/bin/python -m pytest --no-cov -k cold_outreach
```

### The five layers

Cheapest first. A behavior is tested at the lowest layer that can show it.

| # | Layer | What it checks | Where today |
|---|-------|----------------|-------------|
| 1 | Unit | Pure logic, no I/O: sender rules, headers and signals, escalation, response parsing, config validation | The legacy test files (see below) |
| 2 | Backend contract | One set of tests run against each LLM backend, each talking to the fake LLM server | No tests yet. `test_harness.py` checks that the fake server speaks both routes |
| 3 | notmuch integration | Code that runs the real `notmuch` on the throwaway database | The 7 `notmuch` tests in `test_harness.py` |
| 4 | End to end | The command line run on the throwaway database and the fake LLM server | No tests yet |
| 5 | Live acceptance | Real mail or a real LLM; run only when the user starts it | No tests yet |

`test_golden_decisions.py` sits beside the layers: it records what the old
pipeline decides, so the new code can be held to the same answers (see
"Golden files").

### Markers

Two markers matter for the rewrite. Both are declared in `pytest.ini`.

**`notmuch`**: the test needs the `notmuch` binary. If the binary is not
installed the test is skipped, not failed.

```bash
venv/bin/python -m pytest --no-cov -m notmuch
```

Runs only those tests. Today: 7 passed, 353 deselected.

```bash
venv/bin/python -m pytest --no-cov -m "not notmuch and not live"
```

Runs everything that needs neither notmuch nor a live service. Today: 353
passed, 7 deselected.

**`live`**: the test uses real mail or a real LLM. `pytest.ini` leaves these
out of every default run (`-m "not live"`). The network guard is off for them.

```bash
venv/bin/python -m pytest --no-cov -m live
```

Runs only the live tests. There are none yet, so today this selects nothing
(360 deselected) and pytest exits with code 5.

Watch out: a `-m` on the command line replaces the one in `pytest.ini`. So
`-m "not notmuch"` alone would also select live tests. Write
`-m "not notmuch and not live"`.

### Fixtures

The fixtures are in `tests/conftest.py`. The code behind them is in
`tests/helpers/`. `tests/test_harness.py` tests the fixtures themselves.

**`notmuch_db`**: a throwaway notmuch database (`helpers/corpus.py`). It
builds two Maildirs under pytest's `tmp_path` and indexes them with the real
`notmuch`:

- `mail/test.gmail/mail/`: laid out like lieer's Maildir, with files named
  `<gmail id>:2,<flags>`.
- `mail/linkedin/`: a second Maildir, for mail the labeler must never touch.

It holds 9 made-up messages (`CORPUS`), one per case:

| Key | Case |
|-----|------|
| `personal` | Mail from a friend; the LLM says `main` |
| `cold_outreach` | A recruiter; the LLM says `cold-outreach` |
| `already_categorized` | Already has a category tag; must be skipped |
| `sender_rule` | A known sender; no LLM call |
| `tab_routed` | Marketing mail, routed to a tab |
| `transaction` | An order receipt |
| `two_files` | One message with two files, one in each Maildir |
| `bad_filename` | A file name with no Gmail id in it |
| `outside_lieer` | Only in the second Maildir; must never be tagged |

The fixture sets `NOTMUCH_CONFIG` to a config file in `tmp_path` for the
whole test, and unsets `NOTMUCH_DATABASE` and `NOTMUCH_PROFILE`. It then asks
notmuch for its database path and fails unless that path is under `tmp_path`.
So code that runs `notmuch` sees this database and never the real one. The
fixture returns an object with helpers: `run(...)` runs a notmuch command,
`tags(key)` and `message_files(key)` look up one corpus message.

**`fake_llm`**: a fake LLM server on `127.0.0.1`, on a free port
(`helpers/fake_llm.py`). It answers ollama's `/api/chat` and the
OpenAI-compatible `/v1/chat/completions`. A test scripts the answers:

```python
fake_llm.script(["main", FakeReply(status=500), "newsletter"])  # in order
fake_llm.answer_by(lambda request_json: "main")                 # computed
```

A plain string is a category. `FakeReply` gives raw text, an HTTP error or a
delay (to cause a timeout). A request with no answer left gets HTTP 500 and
is counted in `fake_llm.unscripted`. `fake_llm.requests` holds every chat
request received.

**Network guard** (`block_network`, runs for every test;
`helpers/network_guard.py`): a connection or DNS lookup to anything but this
machine raises `NetworkBlockedError`. Localhost and Unix sockets pass. Tests
marked `live` are exempt. The guard covers the Python process of the test
only, not programs the test starts.

**`dummy_key_file`**: a file in `tmp_path`, mode 0600, holding a made-up API
key. The same string is `tests.helpers.DUMMY_KEY`, so a test can search logs
and error text for it to prove the key does not leak.

### Golden files

`tests/golden/` holds recorded answers that a test compares against.

- `decisions.json`: what the old pipeline decides for each corpus message:
  the category, where it came from (`rule`, `llm` or `escalated`) and the
  actions (labels, archive, tab, star, mark as read). The two messages the
  old pipeline never saw are recorded as `skipped`.
- `old_pipeline_config.yaml`: the settings used for that run. It copies the
  production transform and load settings, with made-up sender rules.

`tests/test_golden_decisions.py` runs the old stages on the corpus, with the
LLM replaced by `fake_llm` and Gmail replaced by a recorder, and compares the
result with `decisions.json`.

```bash
venv/bin/python -m pytest --no-cov tests/test_golden_decisions.py
```

Today: 3 passed.

This file is the safety net of the rewrite: the new code must give the same
decisions. So a failing golden test means "the behavior changed", and the
normal fix is in the code, not in the golden file.

Regenerate the file only when a change in behavior is wanted and agreed:

```bash
UPDATE_GOLDEN=1 venv/bin/python -m pytest --no-cov tests/test_golden_decisions.py
git diff tests/golden/
```

The first command rewrites `decisions.json` from the current behavior. The
second shows what changed; with no change in behavior it prints nothing. Read
the diff line by line, and say in the commit message why each decision
changed.

### Rules

- **Red first.** Write the test for the new behavior, see it fail, then write
  the code. The bead notes name the test that went red.
- **Record before changing.** Old behavior that must stay is pinned by a test
  before the code under it is touched.
- **Port, do not rewrite.** When logic moves, its old tests move with it.
- **Delete a test only when the thing it guards is deleted.** The bead lists
  the deleted tests and the reason.
- **No real network, key, mail or credentials files** in any test that is not
  marked `live`.

## Legacy pipeline tests

These parts are removed at the cutover (bead gmail-llm-labeler-9fs.2).

The files below test the old pipeline (Gmail API, SQLite, stages). They are
plain pytest files with mocked dependencies, and they run in the default run
above.

| File | What it tests |
|------|---------------|
| `test_database.py` | `EmailDatabase` |
| `test_email_processor.py` | `EmailProcessor` (Gmail operations) |
| `test_gmail_utils.py` | `gmail_utils` functions |
| `test_llm_service.py` | `LLMService`, ollama and OpenAI |
| `test_llm_log.py` | The read-only LLM log analysis tool |
| `test_pipeline_config.py` | `PipelineConfig`: YAML loading and load-time validation |
| `test_pipeline_orchestrator.py` | The pipeline orchestrator |
| `test_pipeline_stages.py` | The extract, transform, load and sync stages |
| `test_review_senders.py` | The `review-senders` command |

Their shared fixtures are in the first part of `conftest.py`:

- Database: `temp_database`, `mock_sqlite_connection`, `email_database`,
  `database_with_data`
- Mocked clients: `mock_gmail_client`, `mock_openai_client`
- Sample data: `sample_email_records`, `sample_enriched_email_records`
- Config: `pipeline_config` (old default categories), `production_like_config`
  (the production shape), `pipeline_context`
- Components: `llm_service`, `real_llm_service`, `email_processor`,
  `mock_email_processor`

Two more fixtures run for every test: `mock_logging` silences the `logging`
module functions, and `isolate_llm_logs` sends the LLM log files to
`tmp_path` so no test writes to the production logs.

`pytest.ini` still declares the markers `unit`, `integration`, `slow`,
`external`, `database`, `gmail` and `llm`. No test uses them.
