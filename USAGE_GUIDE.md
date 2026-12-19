# Gmail LLM Labeler - Usage Guide

One command, `gmail-llm` (installed in `venv/bin` by `pip install -e .`),
with four subcommands:

- `label` syncs with Gmail (`gmi`), classifies mail, writes the result as
  notmuch tags and pushes them to Gmail.
- `review-senders` lists the senders that no sender rule covers yet.
- `validate-config` checks a config file (see "Config errors").
- `llm-log` reads the LLM logs.

The Taskfile wraps the usual calls: `task run` (one `label` cycle; the
scheduler runs `bin/gmail-llm-labeler`, see the README),
`task dry-run`, `task review-senders`, `task validate-config`, `task eval-model`.

Every key of the config file is in
[docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## `label`

`label` runs one whole cycle:

1. It takes the cycle lock (see "One run at a time").
2. `gmi sync`: lieer pushes your own tag edits to Gmail, then pulls the new
   mail.
3. It finds the mail to classify with notmuch, picks a category for each
   message, and changes the message's tags with `notmuch tag --batch`.
4. `gmi push`: lieer turns the new tags into Gmail labels.

lieer's repo is the parent of `extract.lieer_maildir`, under notmuch's
`database.path`. `gmi` must be on your PATH.

With `--dry-run` it only does step 3, and prints the tag changes instead of
writing them. It takes no lock and runs no `gmi`.

### Run it

Run from the repo root. You need `notmuch` on your PATH, a notmuch database
that holds lieer's Maildir, and ollama with the model named in the config.
(To ask a remote model instead, for one run, see "The two LLM backends".)

Look first, then write:

```bash
venv/bin/gmail-llm label --config examples/label.yaml --dry-run
venv/bin/gmail-llm label --config examples/label.yaml
```

`examples/label.yaml` is a small config for this command. Before you use it
on your own mail, set `extract.lieer_maildir` in it. Without `--config`,
`label` reads `config/default.yml` with your `config/local.yml` merged over
it.

The outputs in this guide come from the test database with the test LLM
(both are described below) and a stub `gmi` that does nothing, with lieer's
Maildir at `me.gmail/mail`. There,
both commands print:

```
# main llm Package left at my door
+main +personal -updates -forums -promotions -social -- id:bad-filename@corpus.test
# main llm Notes from today
+main +personal -updates -forums -promotions -social -- id:two-files@corpus.test
# transaction llm Your receipt for order #12345
+transaction +updates -personal -forums -promotions -social -- id:transaction@corpus.test
# marketing llm 48-hour sale: 30% off everything
+marketing +updates -personal -forums -promotions -social -- id:tab-routed@corpus.test
# newsletter rule New post: notes on gardening
+newsletter +forums -personal -updates -promotions -social -- id:sender-rule@corpus.test
# cold-outreach escalated Head of Engineering opportunity at a Series A startup
+cold-outreach -inbox -- id:cold-outreach@corpus.test
# main llm Dinner Saturday?
+main +personal -updates -forums -promotions -social -- id:personal@corpus.test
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
venv/bin/python -m pytest tests/test_label_dry_run.py tests/test_label_apply.py tests/test_label_idempotence.py tests/test_label_abort.py
```

Today: 31 passed.

Before handing off a change, run `task check`: ruff and `mypy --strict` on
the package and the tests, then the whole test suite.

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
| `apply_category_tab` | `+<tab tag>` and `-<tag>` for the four other tabs | shown in that inbox tab only |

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

A message sits in one tab only, so the line that adds one tab tag also removes
the four others. For `updates` it is `+updates -personal -forums -promotions
-social`. Gmail would drop the old tab by itself; the line says so, so that
lieer does not find the old tab tag in conflict. Removing a tag the message
does not have is harmless.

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
venv/bin/gmail-llm label --config examples/label.yaml
```

It prints no tag line, asks the LLM nothing and exits with code 0. On
standard error it logs `label: 0 message(s) selected`.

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
+newsletter +forums -personal -updates -promotions -social -- id:sender-rule@corpus.test
```

The exit code is what a calling script should check:

- **0**: every selected message was tagged.
- **1**: the run finished, but at least one message could not be
  classified. It has no category tag and the next run tries it again.
- **2**: the run could not do its job: a config error, `gmi sync` or
  `gmi push` failing, notmuch missing or failing, or the run stopped after
  too many failures in a row. The cause is printed on standard error as
  `label: error: ...`.

On code 1, `label` has already pushed the tags it wrote. On code 2 it pushes
nothing: the next run's `gmi sync` pushes the tags that were written before
the stop. A scheduler should warn on 1 and alert on 2.

### One run at a time

A run that a timer starts can overlap with one you start by hand. Both would
run `gmi` on the same repo. So `label` (without `--dry-run`) first takes a
lock: the directory `~/.local/state/gmail-llm-labeler/cycle.lock`, holding
the run's process id. The path does not depend on `TMPDIR`, which differs
between a terminal and a Shortcuts automation.

When another run holds the lock, `label` prints on standard error

```
label: another run holds /Users/you/.local/state/gmail-llm-labeler/cycle.lock; nothing to do
```

and exits with code 0 at once. When the process named in the lock is gone
(it was killed, or the Mac restarted), the next run takes the lock over. The
lock is removed when the run ends, whatever its exit code.

### Config errors

The whole config is checked before any mail is read. A wrong file stops the
command with exit code 2 and writes no tag. `validate-config` runs the same
check alone:

```bash
venv/bin/gmail-llm validate-config examples/label.yaml
```

```
✓ Configuration file is valid: examples/label.yaml

Configuration summary:
  lieer Maildir: me.gmail/mail
  LLM: ollama (model: qwen2.5:7b)
  Categories: transaction, newsletter, marketing, cold-outreach, main
  Sender rules: 1
```

It exits with code 0 for a valid file. For a wrong one it prints the error
on standard error and exits with code 2. With no file named, it checks
`config/default.yml` with `config/local.yml`.

Earlier versions of this tool read more keys. A file that still has one of
them is refused, and the error names every such key and what to use instead.
For example, this file:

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
validate-config: error: invalid configuration in old.yaml: 1 validation error for LabelFile
  Value error, key(s) that were removed; delete them:
  pipeline.dry_run (use the --dry-run flag)
  pipeline.extract.gmail_query (use pipeline.extract.notmuch_query)
  pipeline.extract.max_results (use the --limit flag)
  pipeline.load.apply_labels (the category tag is always written: it marks a message done) [type=value_error, input_value={'pipeline': {'dry_run': ...{'apply_labels': True}}}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/value_error
```

The bracket and the last line come from pydantic, the library that checks
the file; you can ignore them. Delete the four keys and the file is valid.
The full list of removed keys is in
[docs/CONFIGURATION.md](docs/CONFIGURATION.md).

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
venv/bin/gmail-llm label --config examples/label.yaml --dry-run --backend openrouter
```

On the test database, with the fake server in OpenRouter's place and a
made-up key, it prints the same 14 lines as the run with ollama (see "Run
it"), and sends 7 requests. Add `--limit 2` to send only two:

```bash
venv/bin/gmail-llm label --config examples/label.yaml --dry-run --backend openrouter --limit 2
```

```
# main llm Package left at my door
+main +personal -updates -forums -promotions -social -- id:bad-filename@corpus.test
# main llm Notes from today
+main +personal -updates -forums -promotions -social -- id:two-files@corpus.test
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
read. The error holds this line:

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

Apart from the tags, only two log files: each LLM answer goes to
`paths.llm_log_file` and each failure to `paths.error_log_file`, both from
the config. Without a `paths:` block they go to
`~/.local/share/gmail-llm-labeler/logs/`. `--dry-run` writes these logs too.
So does a run with `--backend openrouter`: the logs stay on your machine, and
each entry holds the message text that was sent. `llm-log` reads them back
(see "`llm-log`" below).

`label` changes no message file. Gmail labels change only through
`gmi push`, from the tags.

### Options

- `--config FILE` (or `-c`): the config file. Without it, `label` reads
  `config/default.yml` and `config/local.yml`.
- `--dry-run`: print the tag lines, write no tag, run no `gmi`, take no
  lock.
- `--backend ollama` or `--backend openrouter`: the LLM to ask. The default
  is `ollama`. See "The two LLM backends".
- `--limit N`: classify at most N messages, the newest N.
- `-v`: log more; `-vv` logs every detail. Without it, `label` logs how many
  messages it selected and each failure. Logs go to standard error, so the
  tag lines on standard output stay clean.

```bash
venv/bin/gmail-llm label --config examples/label.yaml --dry-run --limit 2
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
- **`invalid configuration in ...`** or **`... does not exist`**, exit
  code 2: the config file is wrong or missing. See "Config errors" above.
- **`notmuch not found on PATH`**, exit code 2.
- **`gmi not found on PATH`**, exit code 2: install lieer, or put the
  directory that holds `gmi` on PATH. Nothing was classified.
- **`gmi sync failed (exit N)`**, exit code 2: lieer's own message is just
  above it. Nothing was classified. Run `gmi sync -C <lieer repo>` yourself
  to see the problem.
- **`gmi push failed (exit N)`**, exit code 2: the tags are written in
  notmuch, and the next run's `gmi sync` pushes them.
- **`another run holds ...cycle.lock; nothing to do`**, exit code 0: see
  "One run at a time". If no run is going, check the process id in
  `cycle.lock/pid`.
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

## `review-senders`

`review-senders` lists the senders that no sender rule covers yet. For each
one it suggests a category, from the tags `label` already gave its mail. You
copy the lines you agree with into `sender_rules`, or let `--write` add the
sure ones for you. After that, `label` gives their mail a category with no
LLM call.

It writes no tag, asks no LLM and does not talk to Gmail. Without `--write`
it only reads.

### Run it

Run from the repo root. You need `notmuch` on your PATH and a notmuch
database that holds lieer's Maildir. It uses the same config as `label`.

```bash
venv/bin/gmail-llm review-senders --config examples/label.yaml --since 2026-11-01
```

On the test database this prints:

```yaml
# 7 senders, 7 messages without a rule. Rules cover 1 of 8 messages (12%).
# New rules only, for senders no rule covers: add them under sender_rules:. Your existing rules are kept.
# ---- unsure: no category tag, under 80% agreement, or under 10 messages ----
#  carol.neighbor@gmail.com:  # no category tag · "Package left at my door"
#  bob.colleague@gmail.com:  # no category tag · "Notes from today"
#  store-receipts.example:  # no category tag · "Your receipt for order #12345"
#  shop-deals.example:  # no category tag · "48-hour sale: 30% off everything"
#  weekly-digest.example: newsletter  # 1/1 · "This week in review"
#  talentbridge-partners.example:  # no category tag · "Head of Engineering opportunity at a Series A star…"
#  alice.friend@gmail.com:  # no category tag · "Dinner Saturday?"
```

The test database has 8 messages under lieer's Maildir. Seven are listed.
The eighth comes from `substack.com`, which `examples/label.yaml` already has
a rule for. Only `weekly-digest.example` has mail with a category tag, and
it agrees 1/1. But it has one message, under the 10 a rule needs by
default, so it is unsure too. With no rule line, there is no `--write` line.

These tests build the test database and check the command:

```bash
venv/bin/python -m pytest tests/test_review_senders.py
```

Today: 88 passed.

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
venv/bin/gmail-llm review-senders --config examples/label.yaml --since 60d
```

The test mail is dated November 2026. While that is less than 60 days ago,
this prints the same list as above.

When the window holds no mail, the command prints only the summary line and
exits with code 0. The test mail is older than 4 weeks, so the default
window gives:

```bash
venv/bin/gmail-llm review-senders --config examples/label.yaml
```

```yaml
# 0 senders, 0 messages without a rule. Rules cover 0 of 0 messages.
```

### `--min-count`

`--min-count N` hides the senders with fewer than N messages in the window.
The default is 1, which hides none. N must be 1 or more.

```bash
venv/bin/gmail-llm review-senders --config examples/label.yaml --since 2026-11-01 --min-count 2
```

Every sender in the test database has one message, so this hides them all:

```yaml
# 0 senders, 0 messages without a rule (7 senders hidden by --min-count). Rules cover 1 of 8 messages (12%).
```

`--min-count` works with `--verbose` too.

### The output

The output is valid YAML on standard output. Every line is either a comment
or a rule, indented by two spaces so that it pastes straight under
`sender_rules:`.

1. **The summary line.** How many senders and messages are listed, how many
   senders `--min-count` hid, and how many of the window's messages a rule
   already covers. The window's messages are all the mail that "Which mail
   it lists" selects, before the rules are applied.
2. **The line `# New rules only, ...`.** The lines are rules to add to the
   ones you have, not a new set to replace them: every sender listed has no
   rule yet. Add them under your `sender_rules:`; keep your existing rules.
   Not shown when no sender is listed.
3. **The sure senders**, grouped by category under a `# <category>` line.
   The groups are in the order of `transform.categories`. In a group, the
   sender with the most messages comes first; senders with the same count
   are in the order of their newest message. A sender is sure when it has a
   suggested category, at least `review.write_min_agreement` of its mail
   with a category tag has that category (default 80%), and it has at least
   `review.write_min_messages` messages in the window (default 10). These
   lines are exactly what `--write` adds.
4. **The unsure senders**, after the line `# ---- unsure: ... ----`, which
   names both thresholds. Each line starts with `#`, so it does nothing if
   you paste it. These are the senders with no suggestion, under the
   agreement, or under the message count. Delete the `#` and fill in or
   change the category to use one.
5. **The rules whose recent mail disagrees**, after the line
   `# ---- rules whose recent mail disagrees ... ----`. Shown only when there
   are some. See below.
6. **The `--write` line.** How many rules `--write` would add for you (the
   sure lines above), and the command to run (see "`--write`"). Not shown
   when no sender is sure, nor with `--write` or `--verbose`.

Each sender line reads:

```
  <key>: <category>  # <agreement>[ of <count>][ (<others>)] · "<subject>", ...
```

- `<key>`: the key to add to `sender_rules`. For a domain listed in
  `transform.personal_domains` (such as `gmail.com`) it is the full address,
  because each address there is a different person. For any other sender it
  is the registered domain: mail from `news@mail.substack.com` is listed
  under `substack.com`.
- `<category>`: the suggested category: the one that most of the sender's
  mail with a category tag has. It is empty when none of the mail has a
  category tag, or when two categories tie for the top.
- `<agreement>`: how sure that is, as `<top>/<tagged>`. `9/10` means 9 of
  the 10 messages with a category tag have the top one. A tie reads
  `tie 1/2`. Mail with no category tag reads `no category tag`.
- ` of <count>`: shown when some of the sender's mail has no category tag;
  `<count>` is all its messages in the window.
- `(<others>)`: the other categories its mail has, with their counts,
  largest first. A message with two category tags counts under both, and
  once in `<tagged>`.
- The subjects: up to 3 different subjects, newest first, each cut at 50
  characters (`…` marks a cut).

For example, a shop with 5 tagged receipts and 1 tagged sale, plus 2
messages not tagged yet, reads:

```
  shop.example: transaction  # 5/6 of 8 (marketing 1) · "Receipt 4", "Sale", "Receipt 3"
```

The subjects are printed on the terminal only. The command logs nothing and
writes no file (except the rules file with `--write`), so your subjects and
headers stay out of the log files.

### Rules whose recent mail disagrees

The last section checks the rules you already have. A rule is listed when
under `review.write_min_agreement` (default 80%) of its mail in the window,
among the mail with a category tag, has the rule's category. The mail of a sender goes to the rule `label` uses
for it: the address rule if there is one, else the domain rule. Mail with
no category tag does not count. A rule with no tagged mail in the window is
not listed.

This is a report only. The command never changes a rule. Each line starts
with `#`, so it does nothing if you paste it.

Each line reads:

```
# <key>: <category>  # recent: <other> <n>/<tagged>, ...
```

`<key>: <category>` is the rule as it is. After `recent:` come the other
categories its mail has, largest first, each with how many of the
`<tagged>` messages carry it.

With the rule `weekly-digest.example: marketing` added to a copy of
`examples/label.yaml`, the test database gives:

```bash
venv/bin/gmail-llm review-senders --config label-copy.yaml --since 2026-11-01
```

```yaml
# 6 senders, 6 messages without a rule. Rules cover 2 of 8 messages (25%).
# New rules only, for senders no rule covers: add them under sender_rules:. Your existing rules are kept.
# ---- unsure: no category tag, under 80% agreement, or under 10 messages ----
#  carol.neighbor@gmail.com:  # no category tag · "Package left at my door"
#  bob.colleague@gmail.com:  # no category tag · "Notes from today"
#  store-receipts.example:  # no category tag · "Your receipt for order #12345"
#  shop-deals.example:  # no category tag · "48-hour sale: 30% off everything"
#  talentbridge-partners.example:  # no category tag · "Head of Engineering opportunity at a Series A star…"
#  alice.friend@gmail.com:  # no category tag · "Dinner Saturday?"
# ---- rules whose recent mail disagrees (report only: no rule is changed) ----
# weekly-digest.example: marketing  # recent: newsletter 1/1
```

Mail keeps the tag it had before a rule was added, and a tag you change by
hand in Gmail comes back to notmuch. So a line here means one of two things:
the rule is new and older mail disagrees, or you keep moving this sender's
mail to another category. In the second case, change the rule.

`--min-count` does not hide these lines. `--verbose` prints them too, after
the YAML list.

### `--verbose`

`--verbose` prints the full list instead, as a YAML list: every message of
every sender, with its headers. Use it when the subjects are not enough to
decide.

```bash
venv/bin/gmail-llm review-senders --config examples/label.yaml --since 2026-11-01 --verbose
```

On the test database this prints:

```yaml
- rule: carol.neighbor@gmail.com
  count: 1
  suggested: null
  agreement: null
  split: {}
  samples:
  - subject: Package left at my door
    headers: {}
    has_unsubscribe: false
- rule: bob.colleague@gmail.com
  count: 1
  suggested: null
  agreement: null
  split: {}
  samples:
  - subject: Notes from today
    headers: {}
    has_unsubscribe: false
- rule: store-receipts.example
  count: 1
  suggested: null
  agreement: null
  split: {}
  samples:
  - subject: 'Your receipt for order #12345'
    headers: {}
    has_unsubscribe: false
- rule: shop-deals.example
  count: 1
  suggested: null
  agreement: null
  split: {}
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
  suggested: newsletter
  agreement: 1/1
  split:
    newsletter: 1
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
  suggested: null
  agreement: null
  split: {}
  samples:
  - subject: Head of Engineering opportunity at a Series A startup
    headers: {}
    has_unsubscribe: false
- rule: alice.friend@gmail.com
  count: 1
  suggested: null
  agreement: null
  split: {}
  samples:
  - subject: Dinner Saturday?
    headers: {}
    has_unsubscribe: false
```

Each entry has:

- `rule`: the key, as above.
- `count`: how many messages from this sender are in the window.
- `suggested`: the suggested category, or `null` (no category tag, or a
  tie).
- `agreement`: `<top>/<tagged>`, or `null` when no mail has a category tag.
- `split`: how many messages carry each category tag, largest first;
  categories with the same count are in the order of
  `transform.categories`.
- `samples`: every one of those messages, with no cap. Each has:
  - `subject`: the subject line.
  - `headers`: the headers that help tell bulk mail from personal mail, when
    the message has them: `list-unsubscribe`, `list-unsubscribe-post`,
    `list-id`, `precedence`, `auto-submitted`, `x-mailer`, `feedback-id`,
    `reply-to`, `return-path`, `sender`.
  - `has_unsubscribe`: true when the message has a `List-Unsubscribe` header
    or the word "unsubscribe" in its body.

With no sender to list, `--verbose` prints `[]`. The rules whose recent
mail disagrees come after the list, as comments.

### `--write`

`--write` prints the same report, then adds its sure lines to the file
that `transform.sender_rules_file` names: what the report shows as a rule
is what `--write` adds, nothing more. A sender is sure when both are true:

- at least `review.write_min_agreement` of its mail with a category tag has
  the suggested category (default 0.8, so 80%);
- it has at least `review.write_min_messages` messages in the window
  (default 10).

Both keys are in the `review:` block of the config (see
[docs/CONFIGURATION.md](docs/CONFIGURATION.md)). `--min-count` applies too:
a sender it hides is not added.

The new rules go in one batch at the end of the `sender_rules:` mapping,
before the next top-level key such as `personal_domains:`. They are grouped
by category, with the agreement as a comment:

```yaml
  # ---- 2026-12-18 review-senders batch ----
  # newsletter
  weekly-digest.example: newsletter  # 1/1
```

The rest of the file stays as it was, comments and order included. The
batch uses the indent of the rules already there. With no `sender_rules:`
key, the batch goes at the end of the file under a new one.

`--write` never changes a rule you have. A rule whose recent mail disagrees
is only reported.

Before it replaces the file, `--write`:

1. reads the new text with the same config, and checks that it gives the
   old rules plus the new ones and nothing else;
2. copies the file to `<file>.bak`;
3. prints the change as a unified diff.

If a step fails, the file is not changed and the command exits with code 2.
When no sender is certain enough, it prints a line that says so and writes
nothing.

On the test database: copy `examples/label.yaml` to `label-copy.yaml`, move
its `sender_rules` and `personal_domains` into a file `rules.yaml` next to
it, set `sender_rules_file: rules.yaml`, and add

```yaml
review:
  write_min_messages: 1
```

because every test sender has one message. Without `--write`, the report
now shows `weekly-digest.example` as a rule and ends with:

```bash
venv/bin/gmail-llm review-senders --config label-copy.yaml --since 2026-11-01
```

```yaml
# 7 senders, 7 messages without a rule. Rules cover 1 of 8 messages (12%).
# New rules only, for senders no rule covers: add them under sender_rules:. Your existing rules are kept.
# newsletter
  weekly-digest.example: newsletter  # 1/1 · "This week in review"
# ---- unsure: no category tag, under 80% agreement, or under 1 message ----
#  carol.neighbor@gmail.com:  # no category tag · "Package left at my door"
#  bob.colleague@gmail.com:  # no category tag · "Notes from today"
#  store-receipts.example:  # no category tag · "Your receipt for order #12345"
#  shop-deals.example:  # no category tag · "48-hour sale: 30% off everything"
#  talentbridge-partners.example:  # no category tag · "Head of Engineering opportunity at a Series A star…"
#  alice.friend@gmail.com:  # no category tag · "Dinner Saturday?"
# --write would add this 1 rule (at least 1 message and 80% agreement): run the same command with --write (gmail-llm review-senders --write, or task review-senders -- --write). It keeps a .bak and prints the diff.
```

Then:

```bash
venv/bin/gmail-llm review-senders --config label-copy.yaml --since 2026-11-01 --write
```

prints that report (minus its `--write` line), then (paths shortened):

```
--- rules.yaml
+++ rules.yaml
@@ -1,5 +1,8 @@
 sender_rules:
   substack.com: newsletter
+  # ---- 2026-12-18 review-senders batch ----
+  # newsletter
+  weekly-digest.example: newsletter  # 1/1
 
 personal_domains:
   - gmail.com
review-senders --write: added 1 rule to rules.yaml (backup: rules.yaml.bak)
```

Run it again and nothing is added:

```
review-senders --write: no sender has at least 1 message and 80% agreement; nothing written
```

With the rules inline in the config, `--write` refuses: it never edits the
config file.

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

1. Run `task review-senders`. Add `-- --min-count 3` to skip the senders
   with only a message or two. Or run `task review-senders -- --write` to
   add the sure lines for you (see `--write`), then go on with the
   unsure lines.
2. Read the sure lines. Copy the ones you agree with under `sender_rules:`,
   as they are:

   ```yaml
   sender_rules:
     substack.com: newsletter
     shop.example: transaction  # 12/12 · "Receipt 4", "Receipt 3"
   ```

   The comment can stay; YAML ignores it. The rules are in the config file,
   or in the file that `transform.sender_rules_file` names (see
   [docs/CONFIGURATION.md](docs/CONFIGURATION.md)).
3. Read the unsure lines. For a sender you know, copy the line, delete the
   `#`, and write the category after the colon. Skip the others: the LLM
   keeps classifying their mail.
4. Run it again. The senders you added are gone from the list. With the rule
   `shop-deals.example: marketing` added to a copy of `examples/label.yaml`,
   the list on the test database has six senders, `shop-deals.example` is
   not one of them, and the rules cover 2 of 8 messages (25%).

5. Read the rules whose recent mail disagrees, if any. Fix the rule by
   hand when the mail is right and the rule is wrong.

A rule changes only the mail that `label` classifies after you add it. Mail
that already has a category tag keeps it.

### When something goes wrong

Every error is printed on standard error with exit code 2.

- **`--since must be one notmuch date with no spaces, quotes or
  parentheses`**: write the date as one word, for example `2weeks` and not
  `"2 weeks"`.
- **`Didn't understand date specification`**: notmuch cannot read the date.
  The message also shows the whole notmuch query.
- **`Argument of min-count expected to be [1..1000000]`**: `--min-count`
  takes a whole number from 1 up.
- **`Invalid sender_rules ... rule values must be one of the configured
  categories`**: a rule names a category that is not in
  `transform.categories`. The message lists the rules to fix.
- **`--write needs transform.sender_rules_file`**: the rules are inline in
  the config. Move them to their own file and name it with
  `transform.sender_rules_file`.
- **`sender_rules: is not a block mapping`** (`--write`): the rules file
  writes `sender_rules:` on one line, as in `{a.com: main}`. Write one rule
  per line.
- **`does not read back as its rules plus the N new rules`** (`--write`): the
  new text would not give the rules it should, for example because the file
  has two `sender_rules:` keys. Fix the file by hand. Nothing was written.
- **`0 of 0 messages` when you expected senders**: check
  `extract.lieer_maildir` and the `--since` window. A wrong directory
  matches nothing and is not an error.
- Other config errors and `notmuch not found on PATH` are the same as for
  `label`.

## `llm-log`

`llm-log` reads the two log files that `label` writes (see "What else it
writes"). It only reads. It finds the files through the `paths:` block of the
same config as `label`.

```bash
venv/bin/gmail-llm llm-log days          # per-day counts
venv/bin/gmail-llm llm-log runs          # one line per run
venv/bin/gmail-llm llm-log show --errors # the failures
venv/bin/gmail-llm llm-log | jq .        # every record as a JSON line
```

After one `label` run on the test database, `days` prints (with the day of
the run):

```
2026-12-17  real=7  test=0
    main=4, transaction=1, marketing=1, cold-outreach=1
```

The count is 7 LLM calls: one for each of six messages, and a second one for
the escalated message. The message a sender rule decides asks no LLM.

To read other files, put the options before the subcommand: `--config FILE`
for another config, or `--log FILE` and `--errors-log FILE` for the two files
themselves.

```bash
venv/bin/gmail-llm llm-log --config examples/label.yaml days
```

A log file that does not exist yet stops the command with
`log file not found: ...`. The error log appears at the first failure, so
`show --errors` says this until then.

## Ollama

`label` starts `ollama serve` itself when the server is down. It talks to
`transform.ollama_base_url` (default `http://localhost:11434/v1`).

Check that the model in the config is downloaded:

```bash
ollama list            # granite4.2:8b should be listed
ollama pull granite4.2:8b
```

Check that the server answers:

```bash
curl http://localhost:11434/api/tags
```

"Connection refused" means ollama is not running and could not be started:
open the Ollama app, or run `ollama serve`. A request that times out
counts as a failed classification; raise `transform.timeout` if a cold model
load is slower than it.

## Compare models (`model_eval`)

`email_labeler/model_eval.py` scores a model on mail that is already
categorized. It does what `label --dry-run` does: sender rules first, then
the LLM, with escalation. Then it compares each answer with the category tag
the message carries. It writes no tag.

```bash
venv/bin/python -m email_labeler.model_eval --model granite4.2:8b \
    --think false --log-dir /tmp/eval/granite --results /tmp/eval/granite.jsonl
```

`task eval-model -- --model granite4.2:8b --log-dir /tmp/eval/granite` runs
the same.

- `--log-dir` is required. The LLM logs go there, never to the default log
  directory.
- `--model` and `--think` replace `transform.model` and `transform.think` for
  this run. `--think default` (the default) keeps the config's value.
- `--corrections FILE` is a YAML mapping, message id -> category, for tags
  that are wrong. Example: mail tagged before a category existed.
- `--query` picks other mail. The default is the inbox, minus `CHAOC` and
  `paton-family`, with a category tag.
- `--limit N` scores N messages. `-v` logs each message as it goes.
- `--backend openrouter` scores the remote model. It sends real mail to
  OpenRouter, so only you start it.

The report, here on the test corpus with a fake LLM:

```text
model: granite4.2:8b (think: False)
messages: 6
model (llm+escalated+failed): 4/5 = 80.0%
overall: 5/6 = 83.3%
by source:
  escalated: 1/1 = 100.0%
  llm: 3/4 = 75.0%
  rule: 1/1 = 100.0%
by truth category (model answers only):
  cold-outreach: 1/1 = 100.0%
  main: 1/1 = 100.0%
  newsletter: 1/2 = 50.0%
  transaction: 1/1 = 100.0%
LLM calls: 6  first (cold load) 0.04s  p50 0.01s  p95 0.04s  max 0.04s
failures: 0

truth -> predicted (source) subject [id]
newsletter -> marketing (llm) 48-hour sale: 30% off everything [id:tab-routed@corpus.test]
```

The first number is the headline. It counts only the messages the model
answered: `llm`, `escalated`, and `failed` (the call timed out or the answer
did not parse). A sender rule asks no model, so it says nothing about the
model. The first call includes loading the model, so it is shown apart. Keep it
under `transform.timeout`.
