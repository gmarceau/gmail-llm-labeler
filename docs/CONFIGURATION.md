# Configuration Guide

The four commands of `gmail-llm` (`label`, `review-senders`,
`validate-config`, `llm-log`) share one config. With `--config FILE` they
read that file alone. Without it they read `config/default.yml` (in the
repo) with `config/local.yml` (gitignored, optional) merged over it: a
mapping in `local.yml` merges key by key, any other value replaces the
default. Put your own settings in `config/local.yml`. `examples/label.yaml`
is a small working file; [USAGE_GUIDE.md](../USAGE_GUIDE.md) describes the
commands.

A value written `${VAR}` (the whole string) is read from the environment
variable `VAR`; an unset or empty variable stops the command. No other
environment variable changes the config.

The file is checked in full before any mail is read. A key that is not listed
here, a value of the wrong type or a missing required value stops the command
with exit code 2. Check a file without running anything:

```bash
venv/bin/gmail-llm validate-config examples/label.yaml
```

It prints `✓ Configuration file is valid: examples/label.yaml` and a short
summary, and exits with code 0. For a wrong file it prints the error on
standard error and exits with code 2. With no file named it checks
`config/default.yml` with `config/local.yml`.

## The smallest file

Three values are required. Everything else has a default.

```yaml
pipeline:
  extract:
    lieer_maildir: me.gmail/mail
  transform:
    model: "qwen2.5:7b"
    categories: ["newsletter", "main"]
```

## Every key

The file has three top-level blocks: `pipeline` (required), `paths` and
`review` (both optional). `pipeline` has three blocks: `extract`,
`transform` and `load`.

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
| `ollama_base_url` | `http://localhost:11434/v1` | Where ollama listens. Write `${OLLAMA_BASE_URL}` to take it from the environment. |
| `openrouter.model` | `z-ai/glm-5.3-flash` | The model `--backend openrouter` asks, as an OpenRouter slug. |
| `openrouter.key_file` | `~/.config/eca/openrouter.key` | The file that holds the OpenRouter API key. The path, never the key. |
| `categories` | required | The category names, at least one. The LLM picks one of them, and its name is the tag. |
| `temperature` | `0.0` | The LLM sampling temperature. |
| `timeout` | `30` | Seconds to wait for one LLM answer. |
| `think` | none | ollama's think switch: `false`, `true`, or `low`, `medium`, `high` for models that take a level. Unset, nothing is sent and the model's default holds. Newer models think by default; their thinking counts against the 500-token answer budget. |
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
`promotions` and `social`. A tab is exclusive in Gmail, so `apply_category_tab`
adds the tab's tag and removes the tags of the other four tabs. Any other name
is refused. So is a category in `category_actions`, in `category_tab_map` or as
the value of a sender rule that is not in `transform.categories`.

`paths`: where the LLM service writes its two logs.

| Key | Default | Meaning |
|-----|---------|---------|
| `llm_log_file` | `~/.local/share/gmail-llm-labeler/logs/llm_interactions.json` | Each LLM answer. |
| `error_log_file` | `~/.local/share/gmail-llm-labeler/logs/categorization_errors.log` | Each LLM failure. |

Both logs hold message text, so keep them private. On Windows the default
directory is `%LOCALAPPDATA%/gmail-llm-labeler/logs/`.

`review`: which senders `review-senders` shows as rules, and so which ones
`review-senders --write` adds to the `sender_rules_file`: the report and
`--write` use the same two keys. `write_min_agreement` is also the share
under which an existing rule is reported as one whose recent mail
disagrees.

| Key | Default | Meaning |
|-----|---------|---------|
| `write_min_agreement` | `0.8` | The suggested category's share of the sender's mail with a category tag. Above 0, at most 1. |
| `write_min_messages` | `10` | The sender's messages in the `--since` window, tagged or not. At least 1. |

## `extract.lieer_maildir`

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

## `extract.notmuch_query`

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
category tags of `config/default.yml`. They change nothing, since done mail
is left out anyway.

If you do not have those two labels, `tag:inbox` is enough. Use `"*"` for all
mail in lieer's Maildir. An empty query is an error.

## `transform.sender_rules_file`

The path is relative to the file given with `--config`, or to `config/`
without one. `config/default.yml` points at `../sender_rules.yaml`, in the
repo root. That file holds real addresses, so it is gitignored: never commit
it. Without `--config` the commands fail until it exists; an empty file is
fine.

`review-senders --write` appends to this file (see USAGE_GUIDE.md). It needs
`sender_rules:` written one rule per line, not as `{...}` on one line.

## `transform.openrouter`: the remote backend

`label` has two LLM backends. ollama runs on your machine and is the
default. openrouter is a paid service on the internet: the text of each
message it classifies is sent there. USAGE_GUIDE.md lists what is sent.

The config cannot choose openrouter. Only the flag `--backend openrouter`
does, for one run, so that a remote model reads your mail only when you
start the run yourself. A file that names openrouter
(`llm_service: openrouter`, or a `backend: openrouter` key under
`transform`) is refused with exit code 2 and this message:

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
  config file. Keep the key file readable by you only (`chmod 600`).

The key file is not read when the config is loaded, so `validate-config`
does not check it. It is read each time a request goes out. A missing or
empty file fails each message with an error that names the file.

These settings of `transform` apply to both backends: `categories`,
`temperature`, `timeout`, `max_consecutive_failures`, `max_content_length`,
the sender rules, `llm_body_mode`, `escalation` and the two prompts.

## Removed keys

Earlier versions of this tool read more keys. A file that still has one of
them is refused. The error names each such key in the file, with what to do
instead (USAGE_GUIDE.md shows an example). Delete the key.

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
