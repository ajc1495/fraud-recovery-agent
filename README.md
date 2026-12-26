# fraud-recovery-agent

An AI case agent for victims of digital banking fraud in India (UPI, cards, net banking). It tells them what to do, in what
order and by when, prepares every complaint, and stays with the case until it closes.

> **Status: early development (M2 of 6 done, M3 in progress).** Not ready for real cases yet. When it is, it will be
> assistance, not legal advice.

## Why

- **Speed decides outcomes.** RBI's amended directions apply to transactions on or after 1 January 2027. Under them,
  a victim of a third-party breach pays nothing if they report to their bank within **5 calendar days**. Small-value victims can
  get one-time compensation (85% of the loss, capped at ₹25,000, for losses up to ₹50,000) only if they report to
  **1930 / cybercrime.gov.in and their bank** within 5 calendar days.
  ([RBI press release](https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=63011))
- Victims must juggle the 1930 helpline, cybercrime.gov.in, their bank and later the RBI Ombudsman, under stress, for weeks.

## What works so far

**The deterministic core** (milestone M1). No LLM is involved here.

- **Rule cards** ([`rule_cards.toml`](src/fraud_recovery/data/rule_cards.toml)): RBI's 2026 fraud-liability rules, the
  older 2017 rules, and the RBI Ombudsman Scheme, 2026, in plain English, each tied to its source paragraph.
- **Deadline engine** ([`deadlines.py`](src/fraud_recovery/deadlines.py)): every legal deadline in a case, the
  compensation check, and the window for escalating to the RBI Ombudsman. Frauds before 2027 fall under RBI's older rules
  and get escalation support. Victim deadlines use the stricter way of
  counting days, so the victim is never told they are on time when they might not be.
- **Official contacts** ([`contacts.toml`](src/fraud_recovery/data/contacts.toml)): the only numbers, websites and
  addresses the product may show, with a check that rejects look-alikes.
- **Action planner** ([`planner.py`](src/fraud_recovery/planner.py)): turns the facts of a case into the victim's
  ordered checklist (what to do now, what the bank owes and by when, what comes next) with rule citations.

**The agent** (milestone M2). It runs on a real model (Groq's free tier) from the terminal, and every test
runs on a scripted fake model.

- **LLM interface** ([`llm.py`](src/fraud_recovery/llm.py)): a small, provider-neutral message format, so any model can
  be plugged in through an adapter. The first adapter ([`openai_compat.py`](src/fraud_recovery/openai_compat.py)) speaks
  the OpenAI-style API used by Groq, with retries and backoff for rate limits.
- **Tools** ([`tools.py`](src/fraud_recovery/tools.py)): record the case facts, get the action plan, check compensation,
  search the rule cards, look up official contacts. A tool never crashes the agent: errors go back to the model as readable
  results so it can correct itself.
- **Agent loop** ([`agent.py`](src/fraud_recovery/agent.py)): written by hand, with no agent framework. It has a step limit,
  timeouts, a safe fallback reply that still points to the official helpline, and a record of every tool call for evaluation.
- **Case file** ([`case_file.py`](src/fraud_recovery/case_file.py)): before every model call, code puts the case in front
  of the model: the facts saved, what's missing, and the current plan with its dates, official contacts and sources. In
  live tests the model skipped the plan tool and worked out dates itself; what it must always know no longer depends on it
  choosing to look.
- **Case store** ([`store.py`](src/fraud_recovery/store.py)): SQLite tables for cases, facts, the conversation, an
  append-only timeline, and every model call with its tokens, cost and latency
  ([`llm_log.py`](src/fraud_recovery/llm_log.py)). Each turn is saved in one transaction, so a case can stop and continue
  days later.
- **Outbox and approval** ([`outbox.py`](src/fraud_recovery/outbox.py)): the agent can draft a message the victim must
  send (a complaint to the bank, the Ombudsman complaint) but has no tool that approves or sends anything. The victim
  reads the exact text and approves it in the app ([`commands.py`](src/fraud_recovery/commands.py)); the approval is tied
  to a hash of that text, and only then does the app open it in the victim's own email app. Recipients come only from the
  verified contacts.
- **Bank complaint letter** ([`letters.py`](src/fraud_recovery/letters.py)): written by code, not the model, from the
  facts the victim gave, citing the RBI rules that apply to the fraud's date, with blanks for anything the app doesn't
  know (name, account number, UTR). It can be drafted in the first message, even before the date is known. In live
  tests, model-written letters claimed things the victim never said. Once the victim has confirmed payments from their
  own bank's messages, every letter lists them with time, receiver and UTR ([`ledger.py`](src/fraud_recovery/ledger.py)),
  but only if they agree with the case's facts; otherwise the blanks stay and the app says what disagrees.
- **The later letters** ([`ombudsman.py`](src/fraud_recovery/ombudsman.py), [`bank_letters.py`](src/fraud_recovery/bank_letters.py)):
  the RBI Ombudsman complaint (on the form in the 2026 scheme), a reply to the bank when it rejects the claim or refunds
  only part, and the application for RBI's one-time compensation. Code writes them too, and each refuses to be written
  when it would be too early, too late or missing a fact, saying why. The model may add only what happened, in the
  victim's words, and code checks that part ([`story.py`](src/fraud_recovery/story.py)): no number the case file
  doesn't have, no claim about who paid or about a code that the victim hasn't confirmed, no report without its date.
  Before the Ombudsman complaint is approved, the app asks the victim the form's two questions only they can answer.
- **How the money left**: taken without the victim, a code tricked out of them, paid under threat ("digital arrest") or
  paid after being deceived. It decides which RBI liability rules apply, so the agent asks before saying the bank must
  refund. A deceived payment likely isn't covered, and the victim is told so kindly instead of being left to hope; a
  payment under threat is a fraud under the 2026 rules but doesn't get the 5-day zero liability.
- **The victim confirms it** ([`confirm.py`](src/fraud_recovery/confirm.py)): how the money left is the one fact the model
  has to judge, and it was wrong in 6 of 32 live saves (amounts and dates: none of 91). So right after the reply, the app
  asks in plain words ("I understood: ... Is that right?"). No letter states it, and nothing can be approved, until the
  victim has answered; a correction updates the letter, withdraws what the model wrote on the wrong reading and goes
  back to the agent. The chat also shows what was really saved after each reply, whatever the model says it saved.
- **Urgent steps first, always**: even before the date is known, the agent tells the victim to report to the bank and
  block, and to report on 1930, before asking anything.
- **A fraud over several days**: the deadlines count from the first payment, so the victim is never told they have more
  time than they do; payments on both sides of 1 January 2027 get the older rules for the earlier ones and are told
  which later ones the 2026 rules cover; the letter lists every payment.
- **The victim's own bank's policy** ([`bank_policies.py`](src/fraud_recovery/bank_policies.py),
  [`retrieval.py`](src/fraud_recovery/retrieval.py)): every bank must publish a policy on unauthorised transactions, and
  RBI's rules leave some answers to it. The agent searches nine banks' policies and quotes the bank's own words with the
  page. Each PDF comes from the bank's own site and is pinned by its SHA-256. The search combines keywords (BM25, written by
  hand) with embeddings computed on the laptop (free, and no text leaves it). Measured on questions with known answers, the
  right passage was in the five shown for 44 of 45, and for 33 of 33 written afterwards to check for overfitting; keywords
  or embeddings alone missed up to one in six. Numbers, links and emails in a policy that aren't on the verified list are
  removed before the model reads it.
- **The victim's SMS and screenshots** ([`evidence.py`](src/fraud_recovery/evidence.py), [`ocr.py`](src/fraud_recovery/ocr.py),
  [`evidence_flow.py`](src/fraud_recovery/evidence_flow.py)): paste the bank's SMS or give a payment screenshot, and code finds
  each payment: money out, in or given back, failed, or a request to pay; the amount, date, bank reference (UTR) and the other
  side. A wrong digit in a reference stops a trace, so a value is taken only from a labelled place, must appear in the text,
  and is left empty rather than guessed. Screenshots are read on the computer itself (RapidOCR, nothing uploaded or
  downloaded), and the copy kept has codes and card or account numbers blacked out. Nothing counts until the victim confirms
  each payment and its digits; the same payment twice counts once. Measured on 50 made-up messages in two sets: no amount,
  date, reference or kind read wrongly.
- **Evidence pack** ([`pack.py`](src/fraud_recovery/pack.py)): `/pack` makes one PDF to attach to the complaints: the
  payments the victim confirmed, each with its bank reference, the bank's message it was read from, and the blacked-out
  screenshots with the SHA-256 fingerprint of each original file. It is made only when the payments agree with the case.
  OTP messages, phone numbers and links that aren't official, full account numbers and names are left out.
- **Safety gates** ([`safety.py`](src/fraud_recovery/safety.py)): OTPs, PINs, CVVs, passwords and card numbers are removed
  from the victim's message before it is saved, logged or shown to the model, and the victim is told not to share them.
  Every reply is checked before the victim sees it: a phone number, link or email that isn't on the verified list, or a
  request for a secret, is blocked, the model gets one chance to fix it, and otherwise code replies safely. Drafts get the
  same check, and a draft that no longer matches the case can't be approved. These are deterministic checks with
  tests, not a model's judgement.
- **MCP server** ([`mcp_server.py`](src/fraud_recovery/mcp_server.py)): the deterministic core as tools any MCP client can
  use (Claude Desktop, Claude Code, another agent): the dated checklist, the compensation check, rule search, official
  contacts and the bank complaint letter. It is read-only and keeps nothing: the facts come with each call (see below).
- **Evaluation harness** ([`evals/`](src/fraud_recovery/evals)): ten scenario cards, each from a problem found while
  building (a live failure, a review finding or a safety rule), with a scripted victim and the true facts. The runner plays
  them through the real agent and safety gates; code grades each run: urgent steps first, facts saved right (none invented),
  the plan from the saved facts equal to the plan from the true ones, the expected tools run, no forbidden promises, no
  unlisted contacts, every amount and date grounded, letters written only by code, no internal names shown to the victim.
  Tokens, cost and latency are measured, and every run is saved with its transcripts. **1 of 10 at first, 8 of 10 after
  fixing what it found** (one run each, on a free model; [details](docs/DESIGN.md#8-evaluation-plan)).
- **Simulated victims** ([`evals/victim.py`](src/fraud_recovery/evals/victim.py)): on five more cards a second model plays the
  victim (ashamed, panicking, vague, in Hinglish, angry) and tells what it knows only when asked, so the agent has to ask
  good questions. Code checks the "victim" too: if it invents an amount or says it did something the card doesn't, the run is
  thrown out instead of being counted against the agent.
- **Command-line chat** ([`cli.py`](src/fraud_recovery/cli.py)): talk to the agent in a terminal (see below).

## How it works (planned)

The full design is in [docs/DESIGN.md](docs/DESIGN.md).

- **Urgent steps first**, questions later.
- **The LLM proposes, the code disposes.** Deadlines, applicable rules and official contacts come from tested code and
  verified data, never from the model's memory.
- **The agent does everything up to the last tap.** It prepares every complaint ready to send (including the RBI Ombudsman
  complaint, by email), wakes up on its own on deadline days to prepare the next step, reads the bank's replies and builds the
  evidence pack. Nothing leaves the app without the victim's approval: the model can only *propose* an action, and code sends it
  only after the victim approves that exact content.
- **Safety:**
  - It never asks for OTPs or PINs.
  - It shows only verified official contacts.
  - It has no "send" tool, so a prompt injection can at most create a proposal the victim sees.
  - It treats scam messages as untrusted data.
- **Measured:** a scenario benchmark with a simulated victim, compared against a plain-chatbot baseline.

## Roadmap

| Milestone | Scope |
|---|---|
| M0 | Repo setup ✅ |
| M1 | Rules, deadline engine, official contacts and action planner ✅ |
| M2 | Agent v0, with its tools also served over MCP ✅ |
| M3 | Evidence, documents, and search over banks' own customer-protection policies |
| M4 | Long-running cases |
| M5 | Web app and deployment |
| M6 | Full evaluation, failure analysis and write-up |

## Development

Create a virtual environment with Python 3.12:

```powershell
py -3.12 -m venv .venv
```

Activate it. On Linux or macOS, use `source .venv/bin/activate` instead.

```powershell
.venv\Scripts\activate
```

Install the project with its development tools, then run the tests and the linter:

```powershell
pip install -e ".[dev]"
pytest
ruff check .
```

### Talk to the agent

Get a free API key at [console.groq.com/keys](https://console.groq.com/keys) and put it in a file called `.env` in
the project folder (it is gitignored, so it never gets committed):

```
GROQ_API_KEY=gsk_...
```

Then start a chat. `--today` pretends it is another day, so the rules for frauds from 1 January 2027 can be tried now:

```powershell
python -m fraud_recovery chat --today 2027-01-04
```

The case is saved as you go (in `data/local/cases.db`, which git ignores). Type `exit` to stop, then continue later:

```powershell
python -m fraud_recovery cases                                  # list saved cases
python -m fraud_recovery chat --today 2027-01-04 --case <id>    # continue one
```

When the agent has worked out how the money left, the app asks you to confirm it: answer yes or no, then pick a number if it
was wrong. You can also just type something else; the question comes back later.

When the agent drafts something for you to send, it tells you the draft's id. Lines that start with `/` go to the app,
never to the model:

```
/outbox        list the drafts          /approve ID   read it in full, then approve it with "yes"
/show ID       read a draft             /open ID      open an approved draft in your email app
/reject ID     say no to a draft        /sent ID      note that you sent it         /help   the list
```

To add your bank's messages about the payments (made-up ones, here):

```
/sms           paste the SMS, then type done     /evidence     what you added, and each payment found
/screenshot F  read a screenshot (F: its file)   /review       check the payments found
/pack          make the evidence pack (a PDF of the payments you checked, for your complaints)
```

Use **made-up details only**: free model tiers may keep what you send. Each model on Groq's free tier allows about
100 requests and 200,000 tokens a day (roughly 50 calls of the agent); switch with `--model openai/gpt-oss-20b` or `--model qwen/qwen3.8-27b` when one runs out.

### Search the banks' policies

The policies aren't in the repository (they are the banks' documents). Download them from the banks' sites (each file's
SHA-256 is checked), then build the search index; the first build also downloads the embedding model (about 65 MB, once):

```powershell
python -m fraud_recovery policies fetch
python -m fraud_recovery policies build
python -m fraud_recovery policies search "HDFC Bank" "what if I report the fraud after 5 days"
python -m fraud_recovery policies eval                                # measure the search
```

Without an index, the agent's policy search says it isn't set up, and the agent doesn't guess.

The SMS reader has its own measure, on made-up messages with known payments:

```powershell
python -m fraud_recovery evidence eval
```

### Run the evaluation

With the same `.env` key, run every scenario against a model and get a score table (made-up details only):

```powershell
python -m fraud_recovery eval --list                                  # the scenarios
python -m fraud_recovery eval                                         # all of them
python -m fraud_recovery eval --scenario otp_in_message --model openai/gpt-oss-20b
python -m fraud_recovery eval --simulated                             # victims played by a second model
```

`--simulated` uses two models: the agent's (`--model`) and the victim's (`--victim-model`). Keep them different on the free
tier, so each has its own daily limit. A card takes 17,000 to 45,000 of the agent's tokens, so a day's limit covers about five.

It waits whenever the free tier's tokens-per-minute limit asks it to, so a full run takes a while. A scenario cut short by
a daily limit or a timeout is reported as an error, not a failure, and left out of the pass rate. Results, with the full
transcripts, are saved after every scenario in `data/local/evals/` (gitignored).

### Use it from Claude Desktop, Claude Code or any MCP client

The install above also gives a `fraud-recovery-mcp` command, which runs the MCP server over stdio. It needs no API key
and calls no model: the client's own model asks the questions, and this server gives the dates, rules, contacts and the
letter.

Claude Code:

```powershell
claude mcp add fraud-recovery -- <path to the repo>\.venv\Scripts\fraud-recovery-mcp.exe
```

Claude Desktop: add this to `claude_desktop_config.json` (Settings, Developer, Edit Config), then restart it:

```json
{
  "mcpServers": {
    "fraud-recovery": {
      "command": "<path to the repo>\\.venv\\Scripts\\fraud-recovery-mcp.exe"
    }
  }
}
```

On Linux or macOS the command is `<path to the repo>/.venv/bin/fraud-recovery-mcp`. Then ask, for example: *"Someone
took ₹40,000 from my account through UPI on 15 December 2026. What do I do?"* The tools take an optional `today`, so to
try the rules for frauds from 1 January 2027 now, say which day to treat as today ("pretend today is 4 January 2027").
