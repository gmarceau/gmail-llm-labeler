# Gmail LLM Labeler

An intelligent Gmail email labeling system that uses Large Language Models (LLMs) to automatically categorize and label emails.

## Prerequisites

Before you begin, you'll need:

1. **Python 3.8+** installed
2. **Gmail account** with access to Gmail API
3. **LLM provider** - choose one:
   - OpenAI API key (requires paid account)
   - Ollama installed locally (free, runs on your machine)
4. **Google Cloud Project** with Gmail API enabled (see setup below)

## Installation

### For Development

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

### For Production

```bash
# Install package
pip install .

# Or with optional Ollama support
pip install ".[ollama]"
```

## Gmail API Setup

To access your Gmail account, you need to create OAuth 2.0 credentials in Google Cloud Platform.

### Step 1: Create a Google Cloud Project

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Click **Select a project** → **New Project**
3. Enter a project name (e.g., "Gmail LLM Labeler")
4. Click **Create**

### Step 2: Enable Gmail API

1. In your project, go to **APIs & Services** → **Library**
2. Search for "Gmail API"
3. Click on **Gmail API**
4. Click **Enable**

### Step 3: Configure OAuth Consent Screen

1. Go to **APIs & Services** → **OAuth consent screen**
2. Choose **External** (unless you have a Google Workspace)
3. Click **Create**
4. Fill in the required fields:
   - **App name**: Gmail LLM Labeler
   - **User support email**: Your email
   - **Developer contact email**: Your email
5. Click **Save and Continue**
6. **Scopes**: Click **Add or Remove Scopes**
   - Search and add: `https://www.googleapis.com/auth/gmail.modify`
   - This allows reading and modifying labels
7. Click **Save and Continue**
8. **Test users**: Add your Gmail address
9. Click **Save and Continue**

### Step 4: Create OAuth Client ID

1. Go to **APIs & Services** → **Credentials**
2. Click **Create Credentials** → **OAuth client ID**
3. Choose **Application type**: Desktop app
4. **Name**: Gmail LLM Labeler
5. Click **Create**
6. Click **Download JSON** - save this as `credentials.json` in your project root
7. Click **OK**

### Step 5: First Run Authentication

The first time you run the application, it will:

1. Open your browser for authentication
2. Ask you to sign in to Google
3. Show a warning "Google hasn't verified this app" - click **Continue** (safe, it's your app)
4. Grant permissions to modify Gmail
5. Generate a `token.json` file for future runs

**Note**: Both `credentials.json` and `token.json` are already in `.gitignore` and will never be committed.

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
# Run all tests with coverage
pytest

# Run specific test file
pytest tests/test_label_config.py

# Run with verbose output
pytest -v

# Run only unit tests
pytest -m unit

# Run only integration tests
pytest -m integration
```

## Project Structure

```
gmail-llm-labeler/
├── email_labeler/
│   ├── cli.py                 # gmail-llm: the subcommands
│   ├── label.py               # label: notmuch search -> classify -> tag lines
│   ├── label_config.py        # the config (pydantic, read with misty-config)
│   ├── classify.py            # sender rules, LLM input, escalation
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

## License

MIT
