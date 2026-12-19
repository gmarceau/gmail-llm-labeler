# Gmail LLM Labeler

`gmail-llm` sorts Gmail mail into categories with an LLM. It reads the mail
from a local copy, through [notmuch](https://notmuchmail.org/), and writes
each category back as a notmuch tag. [lieer](https://github.com/gauteh/lieer)
(`gmi`) syncs the mail down from Gmail and the tags back up as Gmail labels.

`gmail-llm` never calls Gmail itself: it runs `gmi` for that. It keeps no
database: a message is done when it carries a category tag.

## How it works

1. `gmi sync` brings new mail into lieer's Maildir, and notmuch indexes it.
2. `gmail-llm label` asks notmuch for the inbox mail that has no category tag
   yet.
3. For each message it picks one category:
   - a sender rule, when the sender is known: no LLM call;
   - otherwise one LLM call that sees the subject, the sender and a few mail
     headers, not the body;
   - when that call answers `main` for a company sender with no rule, a
     second call that also sees the first 10 lines of the body.
4. It writes the tags with `notmuch tag --batch`: the category, the Gmail
   inbox tab, and `-inbox` for a category you chose to archive.
5. `gmi push` turns the tags into Gmail labels.

`gmail-llm label` runs steps 1 to 5 in one go (see Scheduled runs).

## What you need

- Python 3.12 or newer.
- `notmuch` on your PATH.
- lieer, set up for your Gmail account (see Mail setup).
- [Ollama](https://ollama.com/), with the model named in the config. The
  default is `granite4.2:8b`:

  ```bash
  ollama pull granite4.2:8b
  ```

- Optional: an OpenRouter API key, for `label --backend openrouter` only.

## Install

```bash
git clone https://github.com/gmarceau/gmail-llm-labeler.git
cd gmail-llm-labeler
python3 -m venv venv
venv/bin/pip install -e ".[dev]"
```

This puts the command at `venv/bin/gmail-llm`. Keep the install editable
(`-e`): the command finds the `config/` directory through the repo it was
installed from.

## Mail setup

lieer does the Google sign-in; `gmail-llm` needs none. The full notmuch and
lieer setup on macOS, from the Google OAuth client to the first tag round
trip, is in
[SETUP.md](https://github.com/gmarceau/emacs-bagatelle--notmuch-lieer-pandoc-openrouter/blob/main/SETUP.md)
of emacs-bagatelle--notmuch-lieer-pandoc-openrouter. In short:

1. Set up lieer for your account (`gmi init`, `gmi pull`) and run `notmuch new`
   so notmuch indexes its Maildir.
2. Name that Maildir in `config/local.yml` (`pipeline.extract.lieer_maildir`,
   see Configuration below).

## Configuration

The settings are in `config/default.yml`, with your own `config/local.yml`
(gitignored) merged over it. No `.env` file is read. Two things to do before
the first run, from the repo root:

1. Write `config/local.yml` with lieer's Maildir, relative to notmuch's mail
   root (`notmuch config get database.path`):

   ```yaml
   pipeline:
     extract:
       lieer_maildir: me.gmail/mail
   ```

2. Create the sender rules file. `default.yml` reads the rules from
   `sender_rules.yaml` in the repo root. That file is gitignored because it
   holds real addresses. Start it with no rule and the freemail domains you
   get personal mail from:

   ```yaml
   sender_rules: {}
   personal_domains:
     - gmail.com
   ```

   On a domain listed in `personal_domains`, each address is a different
   person: a rule names one address, and the second LLM call is skipped.

Then check the config:

```bash
venv/bin/gmail-llm validate-config
```

The default categories are `transaction`, `newsletter`, `marketing`,
`cold-outreach` and `main`. The category names, the prompt that describes
them and the tags written for each one are all in `config/default.yml`;
change them in `config/local.yml`. Read the prompt before your first run: it
names its author's newsletters and family.

To use one file instead of the two, pass `--config FILE` to any command.
[examples/label.yaml](examples/label.yaml) is a small commented one. Every
key is described in [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Usage

Look first, then write:

```bash
venv/bin/gmail-llm label --dry-run     # print the tag changes, write nothing
venv/bin/gmail-llm label               # classify the new mail and write the tags
```

Both print two lines per message: a comment with the category, where it came
from and the subject, then the tag changes that were written.

```
# newsletter rule New post: notes on gardening
+newsletter +forums -personal -updates -promotions -social -- id:sender-rule@corpus.test
```

You can run `label` as often as you like. A second run finds nothing left to
do.

The other commands only read:

```bash
venv/bin/gmail-llm review-senders      # senders with no rule yet, as rule lines
venv/bin/gmail-llm validate-config     # check the config
venv/bin/gmail-llm llm-log days        # LLM calls per day, from the logs
```

Run `review-senders` every two weeks or so. It lists the senders of the last
4 weeks that no sender rule covers, each with a category suggested from the
tags `label` already gave its mail, and the rules whose recent mail
often gets another category. Copy the lines you agree with into
`sender_rules` in `sender_rules.yaml`, by domain or by address:

```yaml
sender_rules:
  substack.com: newsletter
  alice.friend@gmail.com: main
personal_domains:
  - gmail.com
```

After that, `label` gives their mail a category with no LLM call.

The Taskfile wraps the usual calls: `task dry-run`, `task run`,
`task review-senders` and `task validate-config`.
[USAGE_GUIDE.md](USAGE_GUIDE.md) walks through each command, with its
output, its exit codes and what to do when something goes wrong.

### The two LLMs

- **ollama** is the default. It runs on your machine, and no mail leaves it.
  `label` starts `ollama serve` itself when the server is down.
- **openrouter** is a paid service on the internet. The subject, sender and
  headers of each message it classifies are sent there, and sometimes the
  top of the body.

Only the flag picks openrouter, for that one run:

```bash
venv/bin/gmail-llm label --dry-run --backend openrouter
```

A config file that names openrouter is refused, so a run you did not start
yourself can never send mail out. The API key is read from a file that holds
the key and nothing else, by default `~/.config/eca/openrouter.key`.

### What it writes

- Tags in notmuch, which `gmi push` turns into Gmail labels. No message file
  is changed.
- The lock `~/.local/state/gmail-llm-labeler/cycle.lock`, while a run goes.
- Two log files, under `~/.local/share/gmail-llm-labeler/logs/` unless the
  config says otherwise. They hold message text, so keep them private.

## Scheduled runs

`bin/gmail-llm-labeler` is the one command to schedule. It runs
`gmail-llm label`, with the local ollama only, which does, in order:

1. `gmi sync`: push your own tag edits, then pull the new mail;
2. classify the new mail and write the tags;
3. `gmi push`: the new tags go to Gmail as labels.

It stops at the first step that fails, prints `label: error: ...` on stderr
and exits 2. When some messages got no category it still pushes the tags it
wrote, then exits 1. When a run is already going, a second one exits 0 at
once and does nothing: the lock is
`~/.local/state/gmail-llm-labeler/cycle.lock` (see USAGE_GUIDE.md, "One run
at a time").

It finds lieer's repo from the config: the parent of `lieer_maildir`, under
notmuch's `database.path`. The script only adds `~/.local/bin` (for `gmi`)
and `/opt/homebrew/bin` (for `notmuch`) to the short PATH a scheduler gives.

On this Mac a Shortcuts personal automation runs it on a timer, with a Run
Shell Script action that calls the script by its full path. To stop the
scheduled runs, open Shortcuts, then Automation, and turn that automation
off; turn it back on to start them again. To run one cycle by hand:

```bash
bin/gmail-llm-labeler
```

## Tests

```bash
task check                                 # ruff, mypy --strict, the whole suite
task test -- tests/test_label_config.py    # some tests only
```

The tests build a throwaway notmuch database of made-up messages and a fake
LLM server. They touch no real mail, no real key and no network.
[tests/README.md](tests/README.md) has the details.

## Project layout

```
gmail-llm-labeler/
├── email_labeler/
│   ├── cli.py                 # gmail-llm and its subcommands
│   ├── label.py               # label: search, classify, write the tags
│   ├── label_config.py        # the config, one pydantic model
│   ├── config.py              # the default log directory
│   ├── errors.py              # CLIError: printed, then exit code 2
│   ├── classify.py            # sender rules, LLM input, escalation
│   ├── headers.py             # header and sender helpers
│   ├── notmuch_mail.py        # reading mail and writing tags with notmuch
│   ├── tag_lines.py           # the lines of notmuch tag --batch
│   ├── review_senders.py      # review-senders
│   ├── llm_log.py             # llm-log
│   ├── llm_service.py         # prompts, answer parsing, LLM logs
│   ├── llm_backend.py         # what a backend must do
│   ├── ollama_backend.py      # local ollama
│   └── openrouter_backend.py  # OpenRouter, on demand only
├── bin/gmail-llm-labeler      # what the scheduler runs: gmail-llm label, with PATH set
├── config/default.yml         # the default config
├── examples/label.yaml        # a small commented config
├── docs/CONFIGURATION.md      # every config key
├── USAGE_GUIDE.md             # every command
├── tests/                     # the pytest suite
├── Taskfile.yml
└── pyproject.toml
```

## Credits

This repo started as a fork of
[gmail-llm-labeler](https://github.com/ColeMurray/gmail-llm-labeler) by Cole
Murray. Thank you, Cole, for the idea of sorting a Gmail inbox with an LLM,
and for the original code: the LLM service and the classification pipeline
this tool grew from.

## License

MIT. See [LICENSE](LICENSE).
