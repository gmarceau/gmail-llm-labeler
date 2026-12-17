# Gmail LLM Labeler - Usage Guide

## The notmuch tool: `label`

This part covers the new tool, which reads mail through notmuch. The legacy
parts below it (from "Overview" on) are removed at the cutover (bead
gmail-llm-labeler-9fs.2).

`label` classifies your mail and writes the result as notmuch tags. It finds
the mail to classify with notmuch, picks a category for each message, and
changes the message's tags with `notmuch tag --batch`. It does not talk to
Gmail: lieer (`gmi`) syncs the tags to Gmail labels.

With `--dry-run` it prints the same tag changes and writes nothing.

### Run it

Run from the repo root. You need `notmuch` on your PATH, a notmuch database
that holds lieer's Maildir, and ollama with the model named in the config.
(To ask a remote model instead, for one run, see "The two LLM backends".)

Look first, then write:

```bash
venv/bin/python -m email_labeler.pipeline.cli label --config examples/label.yaml --dry-run
venv/bin/python -m email_labeler.pipeline.cli label --config examples/label.yaml
```

`examples/label.yaml` is a small config for this command. Before you use it
on your own mail, set `extract.lieer_maildir` in it (see
[docs/CONFIGURATION.md](docs/CONFIGURATION.md)). Without `--config`, `label`
reads `config/default.yml` with your `config/local.yml` merged over it.

On the test database, with the test LLM, both commands print:

```
# main llm Package left at my door
+main +personal -- id:bad-filename@corpus.test
# main llm Notes from today
+main +personal -- id:two-files@corpus.test
# transaction llm Your receipt for order #12345
+transaction +updates -- id:transaction@corpus.test
# marketing llm 48-hour sale: 30% off everything
+marketing +updates -- id:tab-routed@corpus.test
# newsletter rule New post: notes on gardening
+newsletter +forums -- id:sender-rule@corpus.test
# cold-outreach escalated Head of Engineering opportunity at a Series A startup
+cold-outreach -inbox -- id:cold-outreach@corpus.test
# main llm Dinner Saturday?
+main +personal -- id:personal@corpus.test
```

The first command changes nothing. After the second, the tags are in notmuch:

```bash
notmuch search 'path:"me.gmail/mail/**"'
```

```
thread:0000000000000008  November 09 [1/1] Carol Neighbor; Package left at my door (inbox main personal unread)
thread:0000000000000007  November 08 [1/1(2)] Bob Colleague; Notes from today (inbox main personal unread)
thread:0000000000000006  November 07 [1/1] Orders; Your receipt for order #12345 (inbox transaction updates)
thread:0000000000000005  November 06 [1/1] Shop Deals; 48-hour sale: 30% off everything (inbox marketing unread updates)
thread:0000000000000004  November 05 [1/1] Some Writer; New post: notes on gardening (forums inbox newsletter unread)
thread:0000000000000003  November 04 [1/1] Weekly Digest; This week in review (inbox newsletter)
thread:0000000000000002  November 03 [1/1] Jordan Recruiter; Head of Engineering opportunity at a Series A startup (cold-outreach unread)
thread:0000000000000001  November 02 [1/1] Alice Friend; Dinner Saturday? (inbox main personal unread)
```

The test database is 9 made-up messages (`tests/helpers/corpus.py`), and the
test LLM is a fake ollama server. These tests build both and check the
command, with and without `--dry-run`:

```bash
venv/bin/python -m pytest --no-cov tests/test_label_dry_run.py tests/test_label_apply.py tests/test_label_idempotence.py tests/test_label_abort.py
```

Today: 31 passed.

Before handing off a change to `label`, run `task check`: ruff and
`mypy --strict` on the `label` modules and their tests, then the whole test
suite.

### What it reads

- The config file given with `--config`.
- The notmuch database, through the `notmuch` program. It asks notmuch which
  database to use (`notmuch config get database.path`).
- The message files that the search selects.

It reads only mail under lieer's Maildir, a directory inside the notmuch
database such as `me.gmail/mail`. You name it with `extract.lieer_maildir`.
Mail in any other Maildir of the same database is never read, classified or
tagged. The test database has 9 messages: 8 under lieer's Maildir and 1 in a
second Maildir. The run above classifies 7 of the 8, because one already has
a category tag.

### What it prints

Two lines per message, newest message first, on standard output:

```
# <category> <source> <subject>
<tag changes> -- id:<message id>
```

The first line is a comment for you. `<source>` says where the category came
from:

- `rule`: a sender rule matched; the LLM was not asked.
- `llm`: one LLM call.
- `escalated`: a second LLM call that also saw the top of the body.

The second line is the line of `notmuch tag --batch` input that was written
for the message: the tags to add (`+`) and remove (`-`), then the message.

Each message is written first and printed after. So the output lists only
what was really written, and a run that stops halfway keeps the messages it
finished. With `--dry-run` the lines are what would be written.

### The tags it writes

The `load` settings of the config give each category a list of actions. Each
action is one tag change:

| Action in the config | Tag change | In Gmail, after lieer syncs |
|----------------------|------------|------------------------------|
| `apply_label` | `+<category>` | the label named like the category |
| `archive` | `-inbox` | out of the inbox |
| `mark_as_read` | `-unread` | read |
| `star` | `+flagged` | starred |
| `apply_category_tab` | `+<tab tag>` | shown in that inbox tab |

The category tag is always added, even for a category whose actions do not
list `apply_label`. It is the mark that the message is done (see below).

The tab comes from `load.category_tab_map`, which names one of Gmail's five
inbox tabs for a category. Each tab is a tag:

| Tab in the config | Tag |
|-------------------|-----|
| `primary` | `personal` |
| `updates` | `updates` |
| `forums` | `forums` |
| `promotions` | `promotions` |
| `social` | `social` |

A category with `apply_category_tab` but no entry in `category_tab_map` gets
no tab tag.

Cold outreach is the one category the example archives. Its actions are
`apply_label` and `archive`, so the message gets `+cold-outreach -inbox`: it
leaves the inbox with no one looking at it. It stays unread and keeps its
label, so you can review the lot with `notmuch search tag:cold-outreach`.

### A second run does nothing

A message is done when it has a category tag: a tag named like one of
`transform.categories`. `label` leaves such mail out of its search, whatever
`extract.notmuch_query` says. It keeps no database and no state file; the
tags in notmuch are the only record.

So you can run it as often as you like. Run the command again on the test
database:

```bash
venv/bin/python -m email_labeler.pipeline.cli label --config examples/label.yaml
```

It prints nothing, asks the LLM nothing and exits with code 0. With `-v` it
logs `label: 0 message(s) selected`.

The example config's query is just `tag:inbox`. The "Weekly Digest" message
above is in the inbox and already had the tag `newsletter`, so even the first
run skipped it.

To classify a message again, remove its category tag:

```bash
notmuch tag -main -- id:personal@corpus.test
```

The next run picks it up. On the test database it prints the two lines for
"Dinner Saturday?" and nothing else.

A message that could not be classified, or was not reached, has no category
tag. The next run picks it up too.

### When the LLM is down

One failed message is skipped: the command logs `cannot classify ...`, goes
on with the others, and exits with code 1 at the end.

Five failures in a row stop the run. The command prints on standard error

```
label: error: stopped after 5 consecutive failures (transform.max_consecutive_failures); the remaining message(s) are left for the next run
```

and exits with code 2. The number is `transform.max_consecutive_failures`
(default 5, at least 1).

- Messages written before the stop keep their tags.
- The others have no category tag, so the next run classifies them.
- Only an LLM answer ends a run of failures. A message matched by a sender
  rule is still tagged, but it does not ask the LLM, so it does not reset the
  count.

On the test database with an LLM that always fails, the run prints one
message, the one a sender rule decides, and stops at the fifth failure:

```
# newsletter rule New post: notes on gardening
+newsletter +forums -- id:sender-rule@corpus.test
```

The exit code is what a calling script should check:

- **0**: every selected message was tagged.
- **1**: the run finished, but at least one message could not be
  classified. It has no category tag and the next run tries it again.
- **2**: the run could not do its job: a config error, notmuch missing or
  failing, or the run stopped after too many failures in a row. The cause is
  printed on standard error as `label: error: ...`.

A cycle script that runs `label` and then `gmi push` can still push after
code 1 or 2, since the tags that were written are good. It should warn on 1
and alert on 2.

### Config errors

The whole config is checked before any mail is read. A wrong file stops the
command with exit code 2 and writes no tag. `validate-config` runs the same
check alone:

```bash
venv/bin/python -m email_labeler.pipeline.cli validate-config examples/label.yaml
```

```
✓ Configuration file is valid: examples/label.yaml

Configuration summary:
  lieer Maildir: me.gmail/mail
  LLM: ollama (model: qwen2.5:7b)
  Categories: transaction, newsletter, marketing, cold-outreach, main
  Sender rules: 1
```

It exits with code 0 for a valid file and 2 for a wrong one.

The config has the same shape as the legacy pipeline's file, but `label`
dropped some of its keys. A file that still has one is refused, and the error
names every such key and what to use instead. For example, this file:

```yaml
pipeline:
  dry_run: false
  extract:
    lieer_maildir: me.gmail/mail
    gmail_query: "is:unread"
    max_results: 100
  transform:
    model: "qwen2.5:7b"
    categories: ["newsletter", "main"]
  load:
    apply_labels: true
```

gives:

```
✗ Configuration file is invalid: Config file 'old.yaml' has key(s) that were removed; delete them:
  pipeline.dry_run (use the --dry-run flag)
  pipeline.extract.gmail_query (use pipeline.extract.notmuch_query)
  pipeline.extract.max_results (use the --limit flag)
  pipeline.load.apply_labels (the category tag is always written: it marks a message done)
```

Delete the four keys and the file is valid. The full list of removed keys is
in [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

Other mistakes are refused the same way: a key that does not exist (a typo),
a missing `lieer_maildir`, `model` or `categories`, an action or a tab that
does not exist, and actions, tabs or sender rules for a category that is not
in `transform.categories`.

### The two LLM backends

`label` can ask one of two LLMs:

- **ollama**, the default. It runs on your machine, and no mail leaves it.
- **openrouter**, a paid service on the internet. The text of each message it
  classifies is sent to OpenRouter.

Only the flag `--backend openrouter` picks openrouter. A remote model reads
your mail only when you start the run yourself, for that one run. No config
file can choose it, so a scheduled run can never send mail out by mistake.
Without the flag, `label` asks ollama.

Try it with `--dry-run` first. It asks OpenRouter (and is billed) but writes
no tag:

```bash
venv/bin/python -m email_labeler.pipeline.cli label --config examples/label.yaml --dry-run --backend openrouter
```

On the test database, with the fake server in OpenRouter's place and a
made-up key, it prints the same 14 lines as the run with ollama (see "Run
it"), and sends 7 requests. Add `--limit 2` to send only two:

```bash
venv/bin/python -m email_labeler.pipeline.cli label --config examples/label.yaml --dry-run --backend openrouter --limit 2
```

```
# main llm Package left at my door
+main +personal -- id:bad-filename@corpus.test
# main llm Notes from today
+main +personal -- id:two-files@corpus.test
```

Drop `--dry-run` to write the tags. The rest of the run is the same as with
ollama: the sender rules, the escalation, the tags, the exit codes.

**The key.** OpenRouter needs an API key. `label` reads it from a file that
holds the key and nothing else. The config gives the path of that file,
never the key itself. The default path is `~/.config/eca/openrouter.key`;
change it with `transform.openrouter.key_file`. Keep the file readable by
you only:

```bash
chmod 600 ~/.config/eca/openrouter.key
```

The key is read when a request goes out. It is sent to OpenRouter in the
request and is never printed or logged.

**The model.** `transform.openrouter.model` names it, as an OpenRouter slug.
The default is `z-ai/glm-5.3-flash`. `transform.model` is the ollama model;
openrouter does not use it.

**What is sent to OpenRouter.** One request per message that needs the LLM,
and a second one when the message is escalated. A message matched by a
sender rule sends nothing. A request holds:

- the prompt, with the list of your category names;
- the message's `Subject` and `From`;
- these headers, when the message has them: `List-Unsubscribe`,
  `List-Unsubscribe-Post`, `List-Id`, `Precedence`, `Auto-Submitted`,
  `X-Mailer`, `Feedback-Id`, `Reply-To`, `Return-Path`, `Sender`;
- for a company sender with no rule, a few lines of facts worked out from
  the sender and the subject, under the word `Signals`;
- the model name.

The body is not sent in the first request. The second request, for an
escalated message, adds the first 10 lines of the body as plain text
(`escalation.body_head_lines`). If you set `llm_body_mode` to `head` or
`full`, every request carries that much of the body. No other header, no
attachment and no other message is sent.

For example, this is the mail part of the request for the "48-hour sale"
message of the test database:

```
Subject: 48-hour sale: 30% off everything
From: Shop Deals <deals@shop-deals.example>
List-Unsubscribe: <https://example.invalid/unsub>
List-Unsubscribe-Post: List-Unsubscribe=One-Click
Precedence: bulk
Feedback-Id: campaign42:shop-deals:example
```

**A config file that names openrouter is refused.** This file:

```yaml
pipeline:
  extract:
    lieer_maildir: me.gmail/mail
  transform:
    llm_service: openrouter
    model: "qwen2.5:7b"
    categories: ["newsletter", "main"]
```

stops `label` and `validate-config` with exit code 2, before any mail is
read. The error says:

```
remote backends run only on demand: pass --backend openrouter
```

Take the line out of the file (or write `llm_service: ollama`) and pass the
flag when you want openrouter. The flag does not get around the check: the
file is refused with it too.

**When the key file is missing or empty.** No request is sent. Each message
that needs the LLM fails with

```
cannot read the openrouter key file /home/you/.config/eca/openrouter.key: No such file or directory
```

or `the openrouter key file ... is empty`. The run then ends like any run
with a failing LLM (see "When the LLM is down"): on the test database it
prints the one message a sender rule decides and stops at the fifth failure
with exit code 2.

### What else it writes

Apart from the tags, only the LLM service's two log files, as in the legacy
pipeline: each LLM answer goes to `paths.llm_log_file` and each failure to
`paths.error_log_file`, both from the config. Without a `paths:` block they
go to `~/.local/share/gmail-llm-labeler/logs/`. The env vars `LLM_LOG_FILE`
and `ERROR_LOG_FILE` are not read (write `${LLM_LOG_FILE}` in the file to use
one). `--dry-run` writes these logs too. So does a run with
`--backend openrouter`: the logs stay on your machine, and each entry holds
the message text that was sent.

It changes no message file and no Gmail label.

### Options

- `--config FILE` (or `-c`): the config file. Without it, `label` reads
  `config/default.yml` and `config/local.yml`.
- `--dry-run`: print the tag lines and write no tag.
- `--backend ollama` or `--backend openrouter`: the LLM to ask. The default
  is `ollama`. See "The two LLM backends".
- `--limit N`: classify at most N messages, the newest N.
- `-v`: also log progress. Logs go to standard error, so the tag lines on
  standard output stay clean.

```bash
venv/bin/python -m email_labeler.pipeline.cli label --config examples/label.yaml --dry-run --limit 2
```

On the untouched test database this prints the first two messages of the
output above (four lines).

### How it finds mail

The module `email_labeler/notmuch_mail.py` does the reading. It runs one
`notmuch search` for the query in `extract.notmuch_query`, with
`path:"<lieer_maildir>/**"` put in front and the done mail left out. That
path term is what keeps every other Maildir out. The search returns messages
newest first, and `--limit` counts messages. For each message it then asks
notmuch for the message's files. A message can have two files, for example a
second copy in another Maildir; it reads the first one by name inside lieer's
Maildir and ignores the rest. The file name itself does not matter: a file
that is not named the way lieer names files is read like any other, and the
message is known by its notmuch message id. If notmuch is missing or fails,
if a file cannot be read, or if a message has no file under lieer's Maildir,
the command prints the cause on standard error, writes no tag and exits
with code 2.

### When something goes wrong

- **Nothing is printed, exit code 0.** The search matched no mail, or all of
  it is done. Check that `extract.lieer_maildir` is right: a wrong directory
  matches nothing and is not an error. This counts the mail notmuch sees
  under it:

  ```bash
  notmuch count 'path:"me.gmail/mail/**"'
  ```

  On the test database it prints `8`.
- **`Config file ... has key(s) that were removed`** or **`Invalid config`**,
  exit code 2: see "Config errors" above.
- **`notmuch not found on PATH`**, exit code 2.
- **`cannot classify ...`**: the LLM failed on that message. The message is
  skipped, the others are still tagged, and the exit code is 1.
- **`stopped after 5 consecutive failures`**, exit code 2: see "When the LLM
  is down" above. Start ollama and run the command again.
- **`remote backends run only on demand: pass --backend openrouter`**, exit
  code 2: the config file names openrouter. See "The two LLM backends".
- **`cannot read the openrouter key file ...`** or **`the openrouter key
  file ... is empty`**: put the key in that file, or set
  `transform.openrouter.key_file` to where it is.
- **`notmuch tag` fails**: the run stops at once with exit code 2 and asks
  the LLM nothing more. The message being written keeps no category tag, so
  the next run picks it up.

## The notmuch tool: `review-senders`

This part also covers the new tool. The legacy parts below it (from
"Overview" on) are removed at the cutover (bead gmail-llm-labeler-9fs.2).

`review-senders` lists the senders that no sender rule covers yet. You read
the list, pick a category for the senders you know, and add them to
`sender_rules`. After that, `label` gives their mail a category with no LLM
call.

It only reads. It writes no tag, asks no LLM and does not talk to Gmail.

### Run it

Run from the repo root. You need `notmuch` on your PATH and a notmuch
database that holds lieer's Maildir. It uses the same config as `label`.

```bash
venv/bin/python -m email_labeler.pipeline.cli review-senders --config examples/label.yaml --since 2026-11-01
```

On the test database this prints:

```yaml
- rule: carol.neighbor@gmail.com
  count: 1
  samples:
  - subject: Package left at my door
    headers: {}
    has_unsubscribe: false
- rule: bob.colleague@gmail.com
  count: 1
  samples:
  - subject: Notes from today
    headers: {}
    has_unsubscribe: false
- rule: store-receipts.example
  count: 1
  samples:
  - subject: 'Your receipt for order #12345'
    headers: {}
    has_unsubscribe: false
- rule: shop-deals.example
  count: 1
  samples:
  - subject: '48-hour sale: 30% off everything'
    headers:
      list-unsubscribe: <https://example.invalid/unsub>
      list-unsubscribe-post: List-Unsubscribe=One-Click
      precedence: bulk
      feedback-id: campaign42:shop-deals:example
    has_unsubscribe: true
- rule: weekly-digest.example
  count: 1
  samples:
  - subject: This week in review
    headers:
      list-unsubscribe: <https://example.invalid/unsub>
      list-unsubscribe-post: List-Unsubscribe=One-Click
      list-id: <weekly.digest.example>
      precedence: bulk
    has_unsubscribe: true
- rule: talentbridge-partners.example
  count: 1
  samples:
  - subject: Head of Engineering opportunity at a Series A startup
    headers: {}
    has_unsubscribe: false
- rule: alice.friend@gmail.com
  count: 1
  samples:
  - subject: Dinner Saturday?
    headers: {}
    has_unsubscribe: false
```

The test database has 8 messages under lieer's Maildir. Seven are listed.
The eighth comes from `substack.com`, which `examples/label.yaml` already has
a rule for.

These tests build the test database and check the command:

```bash
venv/bin/python -m pytest --no-cov tests/test_review_senders.py
```

Today: 27 passed.

### Which mail it lists

- Only mail under lieer's Maildir (`extract.lieer_maildir`), like `label`.
- Only mail received in the `--since` window.
- Of that, the mail that `extract.notmuch_query` selects, plus the mail that
  already has a category tag. So mail that `label` tagged on an earlier run
  is still listed. Sent mail and mail you archived by hand are not.
- Minus every sender that a rule covers: its address or its domain is a key
  of `sender_rules`.

### `--since`

`--since` says how far back to read. It takes one notmuch date: `4weeks`,
`30d`, `2026-12-01`. The default is `4weeks`.

```bash
venv/bin/python -m email_labeler.pipeline.cli review-senders --config examples/label.yaml --since 60d
```

The test mail is dated November 2026. While that is less than 60 days ago,
this prints the same list as above.

When the window holds no uncovered sender, the command prints an empty list
and exits with code 0. The test mail is older than 4 weeks, so the default
window gives:

```bash
venv/bin/python -m email_labeler.pipeline.cli review-senders --config examples/label.yaml
```

```yaml
[]
```

### The output

The output is YAML on standard output: one entry per sender, the sender with
the most messages first. Senders with the same count are in the order of
their newest message.

- `rule`: the key to add to `sender_rules`. For a domain listed in
  `transform.personal_domains` (such as `gmail.com`) it is the full address,
  because each address there is a different person. For any other sender it
  is the registered domain: mail from `news@mail.substack.com` is listed
  under `substack.com`.
- `count`: how many messages from this sender are in the window.
- `samples`: every one of those messages, with no cap. Each has:
  - `subject`: the subject line.
  - `headers`: the headers that help tell bulk mail from personal mail, when
    the message has them: `list-unsubscribe`, `list-unsubscribe-post`,
    `list-id`, `precedence`, `auto-submitted`, `x-mailer`, `feedback-id`,
    `reply-to`, `return-path`, `sender`.
  - `has_unsubscribe`: true when the message has a `List-Unsubscribe` header
    or the word "unsubscribe" in its body.

The samples are printed on the terminal only. The command logs nothing and
writes no file, so your subjects and headers stay out of the log files.

### Every two weeks

The Taskfile has an entry for the review. It reads the config in `config/`
(`config/default.yml` with your `config/local.yml` merged over it), and the
last 4 weeks of mail:

```bash
task review-senders
```

Flags go after `--`:

```bash
task review-senders -- --since 2026-11-01 --config examples/label.yaml
```

On the test database this second command prints the same list as in
"Run it".

The workflow:

1. Run `task review-senders`.
2. Read the entries from the top. For each sender you know, pick one of the
   categories of `transform.categories`. Skip the senders you are not sure
   about: the LLM keeps classifying their mail.
3. Add one line per sender to `sender_rules`, the `rule` value as the key:

   ```yaml
   sender_rules:
     substack.com: newsletter
     shop-deals.example: marketing
   ```

   The rules are in the config file, or in the file that
   `transform.sender_rules_file` names (see
   [docs/CONFIGURATION.md](docs/CONFIGURATION.md)).
4. Run it again. The senders you added are gone from the list. With the rule
   above added to a copy of `examples/label.yaml`, the list on the test
   database has six entries and `shop-deals.example` is not one of them.

A rule changes only the mail that `label` classifies after you add it. Mail
that already has a category tag keeps it.

### When something goes wrong

Every error is printed on standard error with exit code 2.

- **`--since must be one notmuch date with no spaces, quotes or
  parentheses`**: write the date as one word, for example `2weeks` and not
  `"2 weeks"`.
- **`Didn't understand date specification`**: notmuch cannot read the date.
  The message also shows the whole notmuch query.
- **`Invalid sender_rules ... rule values must be one of the configured
  categories`**: a rule names a category that is not in
  `transform.categories`. The message lists the rules to fix.
- **`[]` when you expected senders**: check `extract.lieer_maildir` and the
  `--since` window. A wrong directory matches nothing and is not an error.
- Other config errors and `notmuch not found on PATH` are the same as for
  `label`.

---

## Overview

This guide explains how to use the gmail-llm-labeler with custom configurations for automatic email categorization using local Ollama LLM models.

## Configuration Files

### Testing Configurations (Dry-Run Mode)

**`config_test_3b.yaml`** - Test with Qwen 2.5 3B model
- 20 emails maximum
- Dry-run mode (no labels applied)
- Faster processing
- Good for initial testing

**`config_test_7b.yaml`** - Test with Qwen 2.5 7B model
- 20 emails maximum
- Dry-run mode (no labels applied)
- Slower but more accurate
- Good for comparison with 3B

### Production Configurations (Labels Applied)

**`config_production_3b.yaml`** - Production with Qwen 2.5 3B
- Up to 5000 emails
- Labels WILL BE APPLIED
- Faster processing
- Recommended for large volumes

**`config_production_7b.yaml`** - Production with Qwen 2.5 7B
- Up to 5000 emails
- Labels WILL BE APPLIED
- Higher accuracy
- Recommended when you have time

---

## Email Categories

### **recruiter**
Cold outreach from recruiters you've never worked with
- Persistent follow-ups
- Generic job opportunities
- Template messages

### **automarketing**
Promotional emails from companies you bought from
- Unwanted marketing
- Sales and special offers
- Automated campaigns

### **charity_activism**
Emails from nonprofits and causes you support
- Fundraising appeals
- Impact reports
- Advocacy campaigns
- NOT donation receipts (those go to "action")

### **newsletter**
Content you subscribe to and read regularly
- Free and paid newsletters
- Industry insights
- Trusted sources
- Includes company newsletters you read

### **action**
Automated transactional emails about YOUR actions
- Order confirmations
- Shipping notifications
- Receipts and payment confirmations
- Donation receipts from charities
- Password resets, verification codes
- NOT conversations with real people

### **main**
Everything else
- Personal emails from friends/family
- Work communications
- Recruiters you've worked with before
- Real human correspondence
- Edge cases

---

## Quick Start

### Step 1: Verify Ollama Models

Check that both models are downloaded:

```bash
ollama list
```

You should see:
- `qwen2.5:3b`
- `qwen2.5:7b`

If missing, download with:
```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
```

### Step 2: Test with 3B Model (Dry-Run)

```bash
cd /Users/gmarceau/code/gmail-llm-labeler
gmail-pipeline run --config config_test_3b.yaml
```

**What happens:**
- Processes 20 emails from your inbox
- Shows categorization results
- NO labels applied (dry-run)
- Creates metrics file

**Expected output:**
```
INFO - Extracting 20 emails from Gmail...
INFO - Categorized email as 'recruiter': "Cold outreach from technical recruiter"
INFO - Categorized email as 'newsletter': "Weekly tech digest from source you subscribe to"
...
INFO - Pipeline completed. 20 emails processed.
```

### Step 3: Review Results

Check metrics:
```bash
gmail-pipeline show-metrics
```

Or view the metrics file directly:
```bash
cat ~/.local/share/gmail-llm-labeler/pipeline_metrics_test_3b.json
```

Check logs for detailed categorization:
```bash
tail -20 ~/.local/share/gmail-llm-labeler/logs/llm_interactions.jsonl
```

### Step 4: Test with 7B Model (Dry-Run)

```bash
gmail-pipeline run --config config_test_7b.yaml
```

**Note:** This will process the SAME 20 emails as the 3B test (uses same database), allowing direct comparison.

### Step 5: Compare Models

View both metrics files:
```bash
cat ~/.local/share/gmail-llm-labeler/pipeline_metrics_test_3b.json
cat ~/.local/share/gmail-llm-labeler/pipeline_metrics_test_7b.json
```

**Compare:**
- Categorization accuracy (did they choose the right categories?)
- Processing speed (3B is faster)
- Explanation quality (7B may provide better reasoning)

### Step 6: Run Production (When Ready)

**Choose your model:**

**Option A: 3B Model (Faster)**
```bash
gmail-pipeline run --config config_production_3b.yaml
```

**Option B: 7B Model (More Accurate)**
```bash
gmail-pipeline run --config config_production_7b.yaml
```

⚠️ **WARNING:** Production configs have `dry_run: false` - labels WILL BE APPLIED!

---

## Common Operations

### Validate Configuration

Before running, validate your config:
```bash
gmail-pipeline validate-config config_test_3b.yaml
```

### Generate Sample Config

To see default configuration:
```bash
gmail-pipeline generate-config --output sample_config.yaml
```

### View Metrics from Last Run

```bash
gmail-pipeline show-metrics
```

### Check Ollama Status

Ensure Ollama is running:
```bash
curl http://localhost:11434/api/tags
```

### Test Ollama Model

Quick test of a model:
```bash
ollama run qwen2.5:3b "Categorize this: 'Hi, I saw your profile and think you'd be a great fit for...'"
```

---

## Understanding the Output

### During Processing

```
INFO - Using Ollama at http://localhost:11434/v1 with model qwen2.5:3b
INFO - Extracting emails from Gmail with query: in:inbox
INFO - Processing batch 1/1 (20 emails)
INFO - Categorized email <ID> as 'recruiter': Cold recruiter outreach
INFO - Categorized email <ID> as 'action': Order confirmation
...
```

### Metrics File Structure

```json
{
  "total_emails": 20,
  "categories": {
    "recruiter": 3,
    "automarketing": 5,
    "newsletter": 4,
    "action": 6,
    "main": 2
  },
  "processing_time": "45.2s",
  "errors": 0
}
```

### Log Files

**LLM Interactions Log** (`llm_interactions.jsonl`):
- Each line is a JSON object
- Contains full LLM request/response
- Includes categorization reasoning

**Error Log** (`categorization_errors.log`):
- Failed categorizations
- Errors with explanations
- Emails that couldn't be processed

---

## Troubleshooting

### Problem: "Connection refused" when running

**Cause:** Ollama is not running

**Solution:**
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# If not, start Ollama (it should auto-start, but if not):
# On macOS, open the Ollama app from Applications
```

### Problem: Model not found

**Cause:** Model not downloaded

**Solution:**
```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
```

### Problem: "Invalid credentials" or Gmail API error

**Cause:** Gmail authentication issue

**Solution:**
```bash
# Remove existing token
rm token.json

# Run again - it will re-authenticate
gmail-pipeline run --config config_test_3b.yaml
```

### Problem: Too slow / timeout errors

**Solutions:**
1. Use 3B model instead of 7B (faster)
2. Increase timeout in config:
   ```yaml
   timeout: 120  # Increase from 60 or 90
   ```
3. Reduce batch size:
   ```yaml
   batch_size: 10  # Reduce from 20 or 50
   ```

### Problem: Categories are inaccurate

**Solutions:**
1. Try 7B model (more accurate)
2. Edit the `user_prompt` in config to add more specific examples
3. Adjust category descriptions for your specific use case

### Problem: No emails processed

**Possible causes:**
- No emails in inbox matching query
- All emails already processed (check database)

**Solution:**
```bash
# Check Gmail query
# Modify config to use different query:
gmail_query: "in:inbox is:unread"  # Only unread
# Or
gmail_query: "in:inbox after:2024/01/01"  # Date filter
```

---

## Tips & Best Practices

### 1. Always Test First

Run dry-run tests before production:
```bash
# Test first
gmail-pipeline run --config config_test_3b.yaml

# Review results, then run production
gmail-pipeline run --config config_production_3b.yaml
```

### 2. Compare Models

Test both models on the same emails:
```bash
# Run 3B
gmail-pipeline run --config config_test_3b.yaml

# Run 7B (processes SAME emails due to shared database)
gmail-pipeline run --config config_test_7b.yaml

# Compare metrics
diff <(cat ~/.local/share/gmail-llm-labeler/pipeline_metrics_test_3b.json) \
     <(cat ~/.local/share/gmail-llm-labeler/pipeline_metrics_test_7b.json)
```

### 3. Monitor Resource Usage

The 7B model uses more RAM and CPU:
```bash
# Check system resources while running
top -pid $(pgrep ollama)
```

### 4. Incremental Processing

Don't process everything at once:
```bash
# Start small
max_results: 100  # First run

# Then increase
max_results: 1000  # Second run

# Finally full
max_results: 5000  # Full run
```

### 5. Custom Queries

Customize what emails to process:
```yaml
# Only recent emails
gmail_query: "in:inbox after:2024/02/01"

# Exclude already labeled
gmail_query: "in:inbox -label:recruiter -label:automarketing"

# Specific sender
gmail_query: "in:inbox from:example.com"
```

### 6. Backup Before Production

```bash
# Backup Gmail before running production
# Use Gmail Takeout or similar

# Or start with dry-run to verify
dry_run: true
```

---

## Files & Locations

### Configuration Files (Project Directory)
```
/Users/gmarceau/code/gmail-llm-labeler/
├── config_test_3b.yaml          # Test config (3B model)
├── config_test_7b.yaml          # Test config (7B model)
├── config_production_3b.yaml    # Production config (3B model)
├── config_production_7b.yaml    # Production config (7B model)
└── USAGE_GUIDE.md              # This file
```

### Data Files (System Location)
```
~/.local/share/gmail-llm-labeler/
├── email_pipeline.db                     # SQLite database
├── logs/
│   ├── llm_interactions.jsonl           # LLM request/response log
│   └── categorization_errors.log        # Error log
├── pipeline_metrics_test_3b.json        # Metrics (test 3B)
├── pipeline_metrics_test_7b.json        # Metrics (test 7B)
├── pipeline_metrics_production_3b.json  # Metrics (prod 3B)
└── pipeline_metrics_production_7b.json  # Metrics (prod 7B)
```

### Gmail Credentials (Project Directory)
```
/Users/gmarceau/code/gmail-llm-labeler/
├── credentials.json  # OAuth credentials (from Google Cloud)
└── token.json        # Access token (auto-generated)
```

---

## Next Steps

After successful testing:

1. ✅ **Review test results** - Check if categorizations are accurate
2. ✅ **Choose your model** - 3B for speed, 7B for accuracy
3. ✅ **Adjust categories if needed** - Edit the `user_prompt` in config
4. ✅ **Run production** - Start with small batch, then increase
5. ✅ **Monitor Gmail** - Check that labels are applied correctly
6. ✅ **Set up automation** - Consider cron job for regular processing

## Support

- **Project docs:** `/Users/gmarceau/code/gmail-llm-labeler/docs/`
- **GitHub:** https://github.com/ColeMurray/gmail-llm-labeler
- **Ollama docs:** https://ollama.ai/docs

---

**Created:** 2026-02-07
**Models:** Qwen 2.5 3B & 7B via Ollama
**Categories:** recruiter, automarketing, charity_activism, newsletter, action, main
