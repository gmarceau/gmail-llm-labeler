# Configuration Guide

## The notmuch tool: settings for `label --dry-run`

This part covers the new tool, which reads mail through notmuch. The legacy
parts below it (from "Quick Start" on) are removed at the cutover (bead
gmail-llm-labeler-9fs.2).

`label --dry-run` takes its settings from the file given with `--config`.
Two settings under `pipeline.extract` say which mail it reads.
`examples/label_dry_run.yaml` is a small working file; USAGE_GUIDE.md
describes the command.

```yaml
pipeline:
  extract:
    lieer_maildir: me.gmail/mail
    notmuch_query: "tag:inbox and not tag:main"
```

### `extract.lieer_maildir`

lieer's Maildir: the directory where lieer keeps the Gmail mail. Required;
there is no default. Only mail under this directory is read.

Write it relative to notmuch's mail root. This prints the root:

```bash
notmuch config get database.path
```

If the root is `/opt/mail` and lieer's Maildir is `/opt/mail/me.gmail/mail`,
the setting is `me.gmail/mail`.

The value must be a plain relative path. An absolute path, a `..` part, a
double quote or one of `* ? [ ]` is refused when the config is loaded.

### `extract.notmuch_query`

Which mail to classify, as a notmuch query (see `notmuch-search-terms(7)`).
The tool puts `path:"<lieer_maildir>/**"` in front of it, so the query can
never reach mail outside lieer's Maildir.

The default is:

```
tag:inbox and not tag:CHAOC and not tag:paton-family and not tag:main and not tag:marketing and not tag:newsletter and not tag:transaction and not tag:cold-outreach
```

In words: mail in the inbox, minus two kinds of mail.

- `CHAOC` and `paton-family`: two labels that are kept out of triage.
- `main`, `marketing`, `newsletter`, `transaction`, `cold-outreach`: the
  five category tags. A message that has one is already classified.

The default names the categories of the production config. If your
`transform.categories` are different, write your own query that leaves out
your category tags.

Use `"*"` for all mail in lieer's Maildir. An empty query is an error.

### Other settings the command uses

- `transform`: the LLM service and model, the categories, the sender rules
  and the escalation settings. They mean the same as in the legacy pipeline.
- `load.category_actions`, `load.default_actions` and
  `load.category_tab_map`: the actions per category. The command prints them
  as tag changes; the table is in USAGE_GUIDE.md.

The other settings (`sync`, `monitoring`, `paths`, and the rest of `extract`)
are not used by this command.

---

## Quick Start

The simplest way to use Gmail LLM Labeler is to just run it - files are automatically stored in the right place for your operating system:

```bash
gmail-pipeline run
```

**Default data locations:**
- Linux/Mac: `~/.local/share/gmail-llm-labeler/`
- Windows: `%LOCALAPPDATA%/gmail-llm-labeler/`

## Customizing File Locations

If you want to store files in a specific location, you have two options:

### Option 1: Environment Variables (Simple)

Create a `.env` file:

```bash
# Store everything in project directory
DATABASE_FILE=./email_pipeline.db
LLM_LOG_FILE=./llm_interactions.jsonl
ERROR_LOG_FILE=./categorization_errors.log
```

### Option 2: YAML Config File (Recommended)

Use a config file for all your settings:

```bash
# Run with config
gmail-pipeline run --config examples/pipeline_config_local.yaml
```

Example `config.yaml`:

```yaml
# File locations (optional - uses defaults if not specified)
paths:
  database_file: ./email_pipeline.db
  llm_log_file: ./llm_interactions.jsonl
  error_log_file: ./categorization_errors.log

# Pipeline settings
pipeline:
  extract:
    source: gmail
    gmail_query: "is:unread"
    max_results: 100

  transform:
    llm_service: ollama
    model: gpt-oss:20b
    categories:
      - "Marketing"
      - "Response Needed / High Priority"
      - "Bills"
      - "Personal"
      - "Other"

  load:
    apply_labels: true
    create_missing_labels: true
```

See [`examples/pipeline_config_local.yaml`](../examples/pipeline_config_local.yaml) for a complete example.

## Configuration Priority

When you set the same value in multiple places:

1. **Environment Variables** (highest priority)
2. **YAML Config File**
3. **Default Values** (lowest priority)

Example: If `DATABASE_FILE` is set in both `.env` and `config.yaml`, the `.env` value wins.

## Available Environment Variables

### File Paths
- `DATABASE_FILE` - SQLite database for email tracking
- `LLM_LOG_FILE` - Log of LLM API interactions
- `ERROR_LOG_FILE` - Error logs
- `TEST_OUTPUT_FILE` - Test results output
- `TEST_SUMMARY_FILE` - Test summary JSON

### API Configuration
- `OPENAI_API_KEY` - OpenAI API key (if using OpenAI)
- `OLLAMA_BASE_URL` - Ollama endpoint (default: `http://localhost:11434/v1`)
- `GOOGLE_CLIENT_ID` - Gmail API client ID
- `GOOGLE_CLIENT_SECRET` - Gmail API client secret

Which LLM backend and model to call is pipeline config, not environment: the
yaml `transform:` block's `llm_service`, `model`, and `gpt_oss_reasoning` are
authoritative. The `LLM_SERVICE`, `OPENAI_MODEL`, `OLLAMA_MODEL`, and
`GPT_OSS_REASONING` env vars are only read when running without a config file
(the `from_env` fallback).

## Security Notes

- Never commit `.env`, `credentials.json`, or `token.json` to version control
- The `.gitignore` file already excludes these files
- Database and log files may contain your email content - keep them secure

## Checking Your Configuration

To see what paths are being used:

```bash
python -c "from email_labeler.config import _path_config; import json; print(json.dumps(_path_config.to_dict(), indent=2))"
```

Or validate your YAML config:

```bash
gmail-pipeline validate-config my_config.yaml
```
