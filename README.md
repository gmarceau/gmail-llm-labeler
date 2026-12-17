# Gmail LLM Labeler

A Gmail email labeling system that uses Large Language Models (LLMs) to automatically categorize and label emails.

## Prerequisites

Before you begin, you'll need:

1. **Python 3.12+** installed
2. **Gmail mail in a local Maildir**: [lieer](https://github.com/gauteh/lieer)
   syncs Gmail into the Maildir, and [notmuch](https://notmuchmail.org/)
   indexes it (see Mail setup below)
3. **LLM**: Ollama installed locally (free, runs on your machine). An
   OpenRouter API key is optional, for `label --backend openrouter` only

## Installation

### For development

```bash
# Clone the repository
git clone https://github.com/ColeMurray/gmail-llm-labeler.git
cd gmail-llm-labeler

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in editable mode with development dependencies
pip install -e ".[dev]"
```

### For production

```bash
pip install .
```

## Mail setup

`gmail-llm` never talks to Gmail. It reads mail with `notmuch` and writes
its result as notmuch tags; lieer syncs the tags to Gmail labels. So the
Google sign-in lives in lieer, not here. The full notmuch and lieer setup on
macOS, from the Google OAuth client to the first tag round trip, is in
[SETUP.md](https://github.com/gmarceau/emacs-bagatelle--notmuch-lieer-pandoc-openrouter/blob/main/SETUP.md)
of emacs-bagatelle--notmuch-lieer-pandoc-openrouter. In short:

1. Set up lieer for your account (`gmi init`, `gmi pull`) and run `notmuch new`
   so notmuch indexes its Maildir.
2. Name that Maildir in `config/local.yml` (`pipeline.extract.lieer_maildir`,
   see Configuration below).

## Configuration

The settings live in `config/default.yml` (in the repo), with your own
`config/local.yml` (gitignored) merged over it; set at least
`pipeline.extract.lieer_maildir` there. `default.yml` reads the reviewed
sender rules from `sender_rules.yaml` in the repo root (gitignored: it holds
real addresses); create it, even empty. No `.env` file is read.

The LLM is ollama on your machine (`transform.model`, `transform.ollama_base_url`).
A remote model (OpenRouter) runs only with `label --backend openrouter`.

Every key is described in [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Usage

One command, `gmail-llm`:

```bash
gmail-llm label --dry-run     # print the tag changes, write nothing
gmail-llm label               # classify the new mail and write the tags
gmail-llm review-senders      # senders with no rule yet, as YAML to paste
gmail-llm validate-config     # check the config
gmail-llm llm-log days        # read the LLM logs
```

The Taskfile wraps these: `task run`, `task dry-run`, `task review-senders`,
`task validate-config`, and `task check` (lint, type-check, tests).
[USAGE_GUIDE.md](USAGE_GUIDE.md) walks through each command.

## Testing

Run the test suite:

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_label_config.py
```

## Project structure

```
gmail-llm-labeler/
├── email_labeler/
│   ├── cli.py                 # gmail-llm: the subcommands
│   ├── label.py               # label: notmuch search -> classify -> tag lines
│   ├── label_config.py        # the config (pydantic, read with misty-config)
│   ├── classify.py            # sender rules, LLM input, escalation
│   ├── headers.py             # header and sender helpers (pure)
│   ├── notmuch_mail.py        # reading mail and writing tags with notmuch
│   ├── tag_lines.py           # notmuch tag --batch lines
│   ├── review_senders.py      # review-senders
│   ├── llm_log.py             # llm-log
│   ├── llm_service.py         # prompts, response parsing, LLM logs
│   ├── llm_backend.py         # the backend interface
│   ├── ollama_backend.py      # local ollama
│   └── openrouter_backend.py  # OpenRouter, on demand only
├── config/default.yml         # the default config
├── examples/label.yaml        # a small commented config
├── docs/CONFIGURATION.md      # every config key
├── tests/                     # pytest suite (no network, no real mail)
├── Taskfile.yml
└── pyproject.toml
```

## Features

- **notmuch and lieer**: reads mail from lieer's Maildir through notmuch and
  writes the result as tags; lieer syncs them to Gmail labels.
- **Known senders first**: a sender rule sets the category with no LLM call.
- **Local LLM**: ollama, with structured output limited to the categories.
- **No state file**: a message is done when it carries a category tag.
- **Dry run**: `label --dry-run` prints the tag changes and writes nothing.

## Credits

This repo started as a fork of
[gmail-llm-labeler](https://github.com/ColeMurray/gmail-llm-labeler) by Cole
Murray. Thank you, Cole, for the idea of sorting a Gmail inbox with an LLM,
and for the original code: the LLM service and the classification pipeline
this tool grew from.

## License

MIT
