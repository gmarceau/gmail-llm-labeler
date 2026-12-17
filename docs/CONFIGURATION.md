# Configuration Guide

## The notmuch tool: the config of `label`

This part covers the new tool, which reads mail through notmuch. The legacy
parts below it (from "Quick Start" on) are removed at the cutover (bead
gmail-llm-labeler-9fs.2).

`label` takes all its settings from the one file given with `--config`,
read alone. Without `--config` it reads `config/default.yml` (in the repo)
with `config/local.yml` (gitignored, optional) merged over it: a mapping in
`local.yml` merges key by key, any other value replaces the default. Put your
own settings in `config/local.yml`. `examples/label.yaml` is a small working
file; USAGE_GUIDE.md describes the command.

A value written `${VAR}` (the whole string) is read from the environment
variable `VAR`; an unset or empty variable stops the command. No other
environment variable changes the config.

The file is checked in full before any mail is read. A key that is not listed
here, a value of the wrong type or a missing required value stops the command
with exit code 2. Check a file without running anything:

```bash
venv/bin/python -m email_labeler.pipeline.cli validate-config examples/label.yaml
```

It prints `✓ Configuration file is valid: examples/label.yaml` and a short
summary, and exits with code 0. For a wrong file it prints the error on
standard error and exits with code 2. With no file named it checks `config/default.yml` plus
`config/local.yml`.

### The smallest file

Three values are required. Everything else has a default.

```yaml
pipeline:
  extract:
    lieer_maildir: me.gmail/mail
  transform:
    model: "qwen2.5:7b"
    categories: ["newsletter", "main"]
```

### Every key

The file has two top-level blocks: `pipeline` (required) and `paths`
(optional). `pipeline` has three blocks: `extract`, `transform` and `load`.

`pipeline.extract`: which mail to classify.

| Key | Default | Meaning |
|-----|---------|---------|
| `lieer_maildir` | required | lieer's Maildir, relative to notmuch's mail root. Only mail under it is read. |
| `notmuch_query` | the inbox query below | Which mail to classify, as a notmuch query. |

`pipeline.transform`: how to classify.

| Key | Default | Meaning |
|-----|---------|---------|
| `llm_service` | `ollama` | The LLM backend of the file. `ollama` is the only value; `openrouter` is refused (see `transform.openrouter` below). |
| `model` | required | The ollama model name, for example `qwen2.5:7b`. |
| `openrouter.model` | `z-ai/glm-5.3-flash` | The model `--backend openrouter` asks, as an OpenRouter slug. |
| `openrouter.key_file` | `~/.config/eca/openrouter.key` | The file that holds the OpenRouter API key. The path, never the key. |
| `categories` | required | The category names, at least one. The LLM picks one of them, and its name is the tag. |
| `temperature` | `0.0` | The LLM sampling temperature. |
| `timeout` | `30` | Seconds to wait for one LLM answer. |
| `max_consecutive_failures` | `5` | Stop the run after this many LLM failures in a row. At least 1. |
| `max_content_length` | `4000` | Longest message text sent to the LLM, in characters. Longer text is cut. |
| `sender_rules` | none | Sender address or domain -> category. A match sets the category with no LLM call. An address wins over its domain. |
| `personal_domains` | none | Freemail domains such as `gmail.com`. Mail from them is never escalated. |
| `sender_rules_file` | none | A second yaml file holding `sender_rules` and `personal_domains`. The path is relative to the config file. When set, its content replaces both keys. |
| `llm_body_mode` | `none` | How much of the body the LLM sees: `none` (headers only), `head` or `full`. |
| `llm_body_head_lines` | `20` | Body lines shown when `llm_body_mode` is `head`. |
| `escalation.enabled` | `true` | Ask the LLM a second time, with the top of the body, when it answers `main` for a company sender that has no rule. Only when `llm_body_mode` is `none`. |
| `escalation.body_head_lines` | `10` | Body lines shown in that second call. |
| `system_prompt` | built in | Your own system prompt. `{categories}` is replaced by the category list. |
| `user_prompt` | built in | Your own user prompt. `{email_content}` is replaced by the message text. |
| `gpt_oss_reasoning` | `medium` | `low`, `medium` or `high`. Used only by the built-in prompt for gpt-oss models. |

`pipeline.load`: what each category does to a message. USAGE_GUIDE.md has the
table from actions to tags.

| Key | Default | Meaning |
|-----|---------|---------|
| `category_actions` | none | Category -> list of actions, for the categories that differ from the default. |
| `default_actions` | `[apply_label]` | The actions of every other category. |
| `category_tab_map` | none | Category -> Gmail inbox tab, used by the action `apply_category_tab`. |

The actions are `apply_label`, `archive`, `mark_as_read`, `star` and
`apply_category_tab`. The tabs are `primary`, `updates`, `forums`,
`promotions` and `social`. Any other name is refused. So is a category in
`category_actions`, in `category_tab_map` or as the value of a sender rule
that is not in `transform.categories`.

`paths`: where the LLM service writes its two logs.

| Key | Default | Meaning |
|-----|---------|---------|
| `llm_log_file` | `~/.local/share/gmail-llm-labeler/logs/llm_interactions.json` | Each LLM answer. |
| `error_log_file` | `~/.local/share/gmail-llm-labeler/logs/categorization_errors.log` | Each LLM failure. |

The env vars `LLM_LOG_FILE` and `ERROR_LOG_FILE` are not read by `label`;
write `llm_log_file: ${LLM_LOG_FILE}` to take a path from the environment.
`sender_rules_file` is relative to the file given with `--config`, or to
`config/` without one. The env var `OLLAMA_BASE_URL` says where ollama is (default
`http://localhost:11434/v1`).

### `extract.lieer_maildir`

lieer's Maildir: the directory where lieer keeps the Gmail mail. Required;
there is no default. Only mail under this directory is read or tagged.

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
The tool changes the query in two ways before it runs it:

- It puts `path:"<lieer_maildir>/**"` in front, so the query can never reach
  mail outside lieer's Maildir.
- It leaves out mail that has a tag named like one of `transform.categories`.
  Such mail is done. You do not need to exclude it yourself.

The default is:

```
tag:inbox and not tag:CHAOC and not tag:paton-family and not tag:main and not tag:marketing and not tag:newsletter and not tag:transaction and not tag:cold-outreach
```

In words: mail in the inbox, minus two labels that are kept out of triage
(`CHAOC` and `paton-family`). The five `not tag:` terms at the end name the
category tags of the production config. They are no longer needed, since done
mail is left out anyway, and they do no harm.

If you do not have those two labels, `tag:inbox` is enough. Use `"*"` for all
mail in lieer's Maildir. An empty query is an error.

### `transform.openrouter`: the remote backend

`label` has two LLM backends. ollama runs on your machine and is the
default. openrouter is a paid service on the internet: the text of each
message it classifies is sent there. USAGE_GUIDE.md lists what is sent.

The config cannot choose openrouter. Only the flag does, for one run:

```bash
venv/bin/python -m email_labeler.pipeline.cli label --config examples/label.yaml --dry-run --backend openrouter
```

This is on purpose. A remote model reads your mail only when you start the
run yourself. A config file is also what a scheduled run reads, so a file
that names openrouter (`llm_service: openrouter`, or a `backend: openrouter`
key under `transform`) is refused with exit code 2 and this message:

```
remote backends run only on demand: pass --backend openrouter
```

What the config does hold is how to call openrouter when the flag asks for
it. Both keys are optional:

```yaml
pipeline:
  extract:
    lieer_maildir: me.gmail/mail
  transform:
    model: "qwen2.5:7b"
    categories: ["newsletter", "main"]
    openrouter:
      model: z-ai/glm-5.3-flash
      key_file: ~/.config/eca/openrouter.key
```

The file above is valid, and its backend is still ollama: `validate-config`
prints `LLM: ollama (model: qwen2.5:7b)` for it.

- `openrouter.model`: the model to ask, as an OpenRouter slug. The default
  is `z-ai/glm-5.3-flash`, checked against OpenRouter's model list on
  2026-12-17. `transform.model` stays the ollama model; openrouter does not
  use it.
- `openrouter.key_file`: the path of a file that holds the API key and
  nothing else. `~` is your home directory. Never write the key itself in a
  config file. Keep the key file readable by you only:

  ```bash
  chmod 600 ~/.config/eca/openrouter.key
  ```

The key file is not read when the config is loaded, so `validate-config`
does not check it. It is read each time a request goes out. A missing or
empty file fails each message with an error that names the file.

These settings of `transform` apply to both backends: `categories`,
`temperature`, `timeout`, `max_consecutive_failures`, `max_content_length`,
the sender rules, `llm_body_mode`, `escalation` and the two prompts.

### Removed keys

The legacy pipeline's config had keys that `label` does not use. A file that
still has one is refused. The error names each such key in the file, with
what to do instead (USAGE_GUIDE.md shows an example). Delete the key.

| Removed key | Instead |
|-------------|---------|
| `paths.database_file` | Nothing. `label` keeps no database: a message is done when it has a category tag. |
| `paths.test_output_file`, `paths.test_summary_file` | Nothing. The test mode is gone. |
| `paths.pipeline_log_dir` | Nothing. `label` logs to standard error; the caller keeps the log. |
| `pipeline.dry_run` | The `--dry-run` flag. |
| `pipeline.continue_on_error`, `pipeline.transform.skip_on_error` | Nothing. `label` always skips a message it cannot classify, and stops after `transform.max_consecutive_failures` failures in a row. |
| `pipeline.max_retries` | Nothing. `label` does not retry; the next run picks the message up again. |
| `pipeline.sync` | Nothing. `label` keeps no database. |
| `pipeline.monitoring` | Nothing. Metrics are gone; use `-v` for more log output. |
| `pipeline.extract.source` | Nothing. `label` reads mail only through notmuch. |
| `pipeline.extract.gmail_query` | `pipeline.extract.notmuch_query`. |
| `pipeline.extract.batch_size` | Nothing. `label` reads the whole query result. |
| `pipeline.extract.max_results` | The `--limit` flag. |
| `pipeline.load.apply_labels` | Nothing. The category tag is always written: it marks a message done. |
| `pipeline.load.create_missing_labels` | Nothing. notmuch tags need no creating. |

The legacy command `run` still reads the legacy file, with these keys, until
the cutover.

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
