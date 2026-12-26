# Design: fraud-recovery-agent

A case agent for victims of digital banking fraud in India. This is a living document: it describes the plan, and parts that
aren't built yet may still change. Last updated 14 December 2026.

> **Words used in this doc:** the **user** means the **fraud victim** using the public app. We, the builders, never touch anyone's case.

---

## 1. The problem

A person in India loses money to a UPI, card or net-banking fraud. To have any chance of getting it back, they must act
**fast** across several separate channels: the **1930** helpline or **cybercrime.gov.in**, their **bank**, sometimes the **police**, and
later the **RBI Ombudsman**. Then they must chase the case for weeks. Most victims panic, don't know the rules, miss deadlines
and give up. Officials report recovery of only about 10% even in major cities ([Whalesbook](https://www.whalesbook.com/news/English/bankingfinance/India-Struggles-as-Digital-Fraud-Victims-See-Low-Recovery-Banks-Face-Pressure/69f4386608235f0c2a3e7a93)).
India's fraud-reporting system has handled over 32.8 lakh complaints, as cited from MHA by [RTI Wiki](https://righttoinformation.wiki/_export/xhtml/recover-money-upi-fraud-2026), a secondary source.

**Why now.** RBI's amended directions on fraudulent electronic banking transactions take effect for transactions on or after
**1 January 2027** ([press release](https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=63011), [directions](https://rbi.org.in/Scripts/NotificationUser.aspx?Id=13543&Mode=0)).
They create a **5-calendar-day window** that decides a lot, and a new **compensation scheme** that most victims will never hear about.
An agent that makes sure nobody misses that window has clear, measurable value.

**What exists:** guides, government portals, paid human drafting services, and RBI's planned chatbot for *its own* complaint
system (ombudsman stage only). As of December 2026, no agent manages a victim's case end to end.

## 2. Users and what success looks like

- **User:** an individual (including sole proprietors) who lost money through an electronic banking transaction at an Indian bank.
  They are stressed, often on a phone, and may write in Hinglish.
- **Success for the user:** every applicable report is made **inside its deadline**, with a strong evidence pack and well-argued
  complaints, and the case is escalated at the right time until it closes.
- **Success for the project:** measured numbers on a scenario benchmark (section 8), a deployed product, and a write-up.

## 3. Scope

**v1 (what we build first)**
- Fraud via UPI, debit/credit card or net banking at **commercial banks** (other bank types have sister directions; add after verifying them).
- Transactions **on or after** 1 Jan 2027 (the 2026 rules) get full support. Transactions **before** it (the older rules) get escalation
  support: report now, the bank's 90 days, and the Ombudsman.
- Urgent first steps → intake → evidence pack → drafted complaints → deadline tracking → reading the bank's reply → escalation.
- English replies; Hinglish input understood. A public web app, mobile-friendly, deployed for anyone to use.
- **The agent does everything up to the last tap.** It does the work on its own; the victim answers a few questions, checks what the agent
  prepared, and approves each outward-facing step with one tap:

  | Step | What the agent does on its own | What the victim does |
  |---|---|---|
  | 1930 | Prepares what to say and which details to have ready; records the reference number afterwards | Taps to call (it must be the victim) |
  | Bank complaint | Writes the complaint with rule citations, addressed to the bank's official grievance email | Checks it, taps **Send** from their own email |
  | cybercrime.gov.in | Prepares every form field, with a copy button for each | Logs in with the OTP on their own phone, pastes, submits, enters the acknowledgement number |
  | Compensation | Prepares the application from the case facts, with the estimate and the conditions met | Checks it and sends it to the bank |
  | Bank's reply | Reads it, checks it against the rules (reasons given? compensation explained?), updates the case, drafts the response | Pastes or forwards the reply |
  | **Ombudsman** | Prepares the full complaint and the evidence pack, ready to email to crpc@rbi.org.in (RBI accepts complaints by email) on the day the window opens | Checks it, taps **Send** |
  | Deadlines | **Wakes up by itself** on deadline days, re-plans, prepares the next step and notifies the victim | Opens the notification |

- **How sending works.**
  - **v1:** the email opens in the victim's **own** email app, already filled in (to, subject, body). Attachments such as the evidence
    pack are added by hand: download it, or on phones use the share button where the browser supports it. It costs nothing, and the app
    never needs access to the victim's account.
  - **Optional later:** sending through the victim's Gmail or Outlook account after they sign in, still with approval of each message.
    Google and Microsoft review such apps before the public can use them.
- **Why the last tap stays with the victim:**
  1. These channels require the **victim's own** login, OTP or registered email. Banks act on complaints from the account holder's registered contact details.
  2. Automating them would mean handling the victim's OTPs, which is the one thing the app must never do (section 7).
  3. Filing a police or regulator complaint *as* someone else is legally risky. The Ombudsman accepts complaints from the complainant or an authorised representative.
  4. The government portals have no public API for this.
  5. These actions are outward-facing and can't be undone, which is exactly where an agent should stop for approval.

**Later:** Hindi and regional-language replies, WhatsApp/Telegram, other bank types, the frozen-funds release process, consumer-court route.

**Non-goals:** legal representation, promising money back, contacting fraudsters, non-financial cybercrime (harassment etc.).

## 4. How the domain works (the rules the agent must get right)

Every rule below is a rule card in [`rule_cards.toml`](../src/fraud_recovery/data/rule_cards.toml), with its source paragraph and the date it was checked.

**Channels (all real, all official):** 1930 helpline and cybercrime.gov.in (the government's fund-freezing system works through these),
the bank's 24x7 fraud reporting channel and grievance process, RBI's complaint system at cms.rbi.org.in (helpline 14448), police.

**Transactions on or after 1 Jan 2027** (RBI's 2026 amendment, read from the notification itself; commercial banks):

| Rule | What it says (paraphrased, with paragraph) |
|---|---|
| Bank negligence | Zero customer liability, whether reported or not (76L) |
| Third-party breach | For an **unauthorised** transaction caused by a failure that is neither the bank's nor the customer's (a UPI app, payment gateway or telecom provider, say; 4(26.1A)): zero liability if reported to the bank **within 5 calendar days**; after that, per the bank's policy (76M) |
| Customer negligence (e.g. shared an OTP) | Customer bears the loss not covered by compensation, until they report it (76N). Loss after reporting is the bank's (76O) |
| Burden of proof | On the bank (76K). A rejection must give reasons and supporting details (76S) |
| Resolution time | Within the bank's policy, max **45 calendar days** (domestic) or 60 (cross-border) (76Q) |
| Reversal | Value-dated to the fraud date, no interest loss (76R). Credit cards: shadow reversal within 5 calendar days |
| **Compensation (new)** | For negligence cases, gross loss up to **₹50,000**: **85% of net loss or ₹25,000, whichever is lower**, once in a lifetime. Conditions: reported to **1930/cybercrime.gov.in AND the bank within 5 calendar days**. The bank pays within 5 calendar days of the application (76T). Applies to frauds up to one year after "the effective date of these Directions" (76U), a date the text doesn't state: our reading is 1 Jan 2027 (para 3(2)), so frauds after 23 Jun 2027 (one year from the date of issue) get "ask the bank", never a confident "eligible" |
| Coercion | A payment the customer made "under coercion or duress" counts as a fraudulent transaction (4(15A)), relevant to "digital arrest" scams. 76L, 76N and 76O are written for any fraudulent transaction, but 76M only for unauthorised ones, so our reading: zero liability only if the bank was at fault, otherwise the bank decides (and compensation if it finds negligence) |

**Transactions before 1 Jan 2027** (RBI's circular of 6 July 2017, later consolidated into the 2025 Responsible Business Conduct
Directions; the 2026 amendment applies only from 1 Jan 2027 and has no transition clause, so applying these to older frauds is our reading):

| Rule | What it says (paraphrased, with paragraph of the 2017 circular) |
|---|---|
| Bank at fault | Zero liability, whether reported or not (6(i)) |
| Third-party breach | Zero liability if reported within **3 working days** of the bank's alert (6(ii)); capped liability **per transaction** at **4–7 working days**: the transaction value or ₹5,000, ₹10,000 or ₹25,000 by account type, whichever is lower (7(ii), Table 1); the bank's policy after that (7) |
| Customer negligence | The customer bears the loss until they report it; the bank bears any loss after (7(i)) |
| Working days | Counted by the home branch's working schedule, excluding the day the alert was received (8). Because that needs the branch's holiday calendar, the product **explains** these windows instead of computing dates |
| Shadow credit | Within 10 working days of the report, value-dated (9) |
| Resolution | Within the bank's policy, max **90 days**; if the bank misses it, it must pay as set out in paras 6 to 9 (10) |
| Burden of proof | On the bank (12) |

**How the money left** decides which liability rules apply, so the agent asks before saying the bank must refund, and saves the answer
only from what the victim said (never assuming, say, that an OTP was shared):

| How the money left | 2026 rules (2027+ frauds) | Older rules |
|---|---|---|
| Taken without the victim (hacked account, cloned card, SIM swap) | A fraud; the 5-day zero liability can apply (76M) | Covered (unauthorised) |
| Made by someone else with a code or password tricked out of the victim | A fraud (4(15A)), but giving credentials is negligence (4(20C)): the loss up to the report is theirs, apart from compensation (76N) | Negligence: the loss up to the report is theirs (7(i)) |
| Paid by the victim under threat ("digital arrest") | A fraud (4(15A)), but not unauthorised: no 5-day zero liability; full refund only if the bank was at fault (76L) | Not covered: the circular is about unauthorised transactions (2) |
| Paid by the victim after being deceived (fake investment, job, sale) | Likely not covered: not made by a third party, not coerced, not unauthorised | Likely not covered |

The last row and the threat row under the older rules are our reading; the texts don't mention such payments. For them the product
still sends the victim to report at once (to stop further loss, and to 1930), shows no liability deadlines, opens the Ombudsman route
after the scheme's own 30 days, and drafts a bank letter that asks for help without claiming a right to a refund.

**Ombudsman** (RBI Integrated Ombudsman Scheme, 2026, in force from 1 July 2026; checked against RBI's press release and RBI's FAQs,
still to be checked against the scheme's own clauses):
- Complain to the bank first and keep proof.
- Then wait 30 days, or the RBI timeline if it is longer (45 or 60 days for 2027+ frauds, 90 under the older rules), or go at once if
  unhappy with the bank's reply.
- File within 90 days of the later of: the end of the bank's time, or its last reply.
- Free, with no agent needed. A police case doesn't block it.
- File online at cms.rbi.org.in, by email to crpc@rbi.org.in, or by post. The 14448 helpline gives information only.
- Awards: up to ₹30 lakh for consequential loss, plus ₹3 lakh for time, expenses and harassment. An Award can be appealed within 30 days.

**How "within N days" is counted.** Legal texts can be read two ways (excluding or including the first day). Deadlines the **victim**
must meet show the stricter, earlier date as `due` (and keep the later one as `latest_possible`); deadlines the **bank** must meet use
the later date. So the victim is never told they're on time when they might not be, and never escalates before the bank's time is up.

**A fraud over several days** keeps two dates: the first payment and the last. RBI counts the 5 days "from the date of its
occurrence", for each transaction (76M); for compensation, the text says the same in the singular for "the fraudulent EBT(s)"
(76T(1)(b)), so a bank may count a claim from the first payment. The ₹50,000 limit is per complaint ("a complaint involving gross loss
… on account of fraudulent EBT(s)"), so it applies to the total. So:
- **"Report by" dates and the rule set count from the first payment**, the safe choice: never a date after a real deadline.
- **A window is "missed" only once the last payment's has closed.** In between, the plan says "report today": later payments may still
  be inside their own 5 days, and compensation becomes "possible", never "eligible", with the amount given as a most.
- **A fraud that began before 1 Jan 2027 and went on after it** has payments under both rule sets (para 3(2) goes by each transaction's
  date). The plan follows the older rules and says the later payments fall under the 2026 rules; the letter asks the bank to apply them.
  The Ombudsman window opens after the longer of the two bank times and its "file by" date counts from the shorter one.

Since M3 the victim can also add their bank's SMS and screenshots: code reads each payment, the victim confirms it, and the first and last
day, the total and the money given back can come from the confirmed payments (section 6, the evidence reader).

**Design consequence:** the rules are **versioned data selected by the transaction date**, not text the LLM remembers.

## 5. Architecture

**Core principle: the LLM proposes, the code disposes.** The LLM does what only an LLM can: understand a panicked story,
read screenshots, ask the right questions, write complaints, interpret a bank's reply. **Code** owns everything that must be right:
deadlines, which rules apply, which contacts are official, what the agent is allowed to say about OTPs, and the case's state.

**Shape: a workflow skeleton with agents inside it.** The case lifecycle is a known process, so it's a **state machine in code**.
Inside each stage, an **agent loop** handles the open-ended work. That's the "use the simplest thing that works" advice from
Anthropic's "Building effective agents", and it's easier to test than one giant free-roaming agent.

```
 Victim (web chat + case page)
          │
          ▼
 ┌──────────────────────────── API server ─────────────────────────────┐
 │ Safety gate IN:  mask OTP/PIN/CVV/card numbers before storing or     │
 │                  sending anything to the LLM                         │
 │          │                                                           │
 │ Case orchestrator (code): state machine → current stage, allowed     │
 │                  tools, context to load                              │
 │          │                                                           │
 │ Agent loop (hand-built: LLM ⇄ tools until done)                      │
 │          │                                                           │
 │   ┌──────┴──────────────────────────────────────────────────────┐    │
 │   │ Case store · Rules KB · Deadline engine · Official contacts │    │
 │   │ Evidence reader (rules + local OCR, no model)               │    │
 │   │ Document drafter · Evidence pack builder                    │    │
 │   │ Outbox: the agent can only PROPOSE an outward action        │    │
 │   └─────────────────────────────────────────────────────────────┘    │
 │ Safety gate OUT: block OTP/PIN requests, unknown phone numbers/links │
 │ Approval gate (code): victim approves the exact content → only then  │
 │                  the app opens the pre-filled email for sending      │
 └──────────────────────────────────────────────────────────────────────┘
          │                                  ▲
          ▼                                  │ wake-ups
   Database: cases, facts, evidence, actions, documents, events, llm_calls
                                             │
       Scheduler (daily): a deadline arrives → wake the agent for that case →
                          it re-plans, prepares the next step, notifies the victim
```

**Who can do what.** The LLM has **no tool that sends anything**. It can only *propose* an action (for example, "email this
complaint to the Ombudsman"). Code stores the proposal with its exact content, shows it to the victim, and acts only after the victim
approves that version. Editing the content means approving again. So even a successful prompt injection can at most create a proposal
that the victim sees.

**Case stages (state machine):**
`URGENT` (block the card or UPI, call 1930, notify the bank: shown **before** any questions) → `INTAKE` (facts, evidence) →
`FILED` (complaints prepared, approved and sent by the victim, with reference numbers) → `AWAITING_BANK` (timer: 45 or 60 days, 90 under
the older rules; the agent wakes when it runs out) → `BANK_REPLIED` (resolved / rejected / partial / asked for documents) → `ESCALATED`
(Ombudsman complaint prepared, approved and sent) → `CLOSED`.
Only code moves a case between stages, and only along allowed edges.

## 6. Components

| Component | What it does | LLM or code |
|---|---|---|
| **LLM interface** ✅ (v0: fake model, Groq) | Our own small, hand-built interface with interchangeable adapters: a fake model for tests (scripted replies, $0), Claude through the official SDK, and one adapter for OpenAI-style APIs (Groq, Gemini, local Ollama). Tool calls are converted to one internal format. Switching models is a config change | Code |
| **Case orchestrator** | Runs the state machine; for each turn, decides the stage, which tools the agent gets, and what context to load | Code |
| **Agent loop** ✅ (v0) | Our own loop over the LLM API: call the model, run the requested tools, feed back results, repeat until it replies. Includes step limits, timeouts and a safe fallback reply. Tools run one at a time in the order asked, because some write to the case; parallel execution can come later for slow, read-only tools. **Push, don't pull:** before every model call, code rebuilds a *case file* at the end of the system prompt (facts saved, what's missing, the rules that apply, and the current plan with spelled-out statuses, allowlisted contacts and titled sources). In live tests the model skipped the plan tool and worked out dates itself; what it must always know can't depend on it choosing to look | Code + LLM |
| **Rules KB** ✅ | Rule cards curated from primary sources: id, plain-English summary, exact quote where available, source, paragraph, regime, date checked | Code (data) |
| **Deadline engine** ✅ | From the facts and the regime: every deadline as an exact date, the compensation check, and the Ombudsman window. Older-rule working-day windows are explained, not computed | Code, unit-tested |
| **Action planner** ✅ | From the facts, rules and deadlines: the victim's ordered checklist (to do, overdue, waiting, not yet, missed, done), each item with dates, rule citations and official contacts | Code |
| **Official contacts** ✅ (v0) | Verified allowlist: 1930, cybercrime.gov.in, cms.rbi.org.in, crpc@rbi.org.in, RBI's 14448. Each bank's grievance email and nodal-officer contacts come next, from the banks' official sites, with source and date checked | Code (data) |
| **Evidence reader** ✅ (v0: SMS and screenshots, by rules) | The victim adds their bank's SMS (`/sms`, pasted) or a screenshot (`/screenshot`), and code finds the payments in them ([`evidence.py`](../src/fraud_recovery/evidence.py)): kind (money out, money in, money given back, a failed payment, a request to pay; an OTP message is none of these), amount, date and time, the bank's reference (UTR/RRN), the rail, the last digits of the accounts or card, the other side's UPI ID. **A wrong value is worse than a missing one**, because a reference has no check digit and one wrong digit stops a trace: values come only from labelled places, each must appear in the message's own text, and where a message has two amounts, dates or references none is chosen. A reference with lookalike letters or the wrong length is reported, never fixed; balances are never read. Screenshots are read **on this machine** ([`ocr.py`](../src/fraud_recovery/ocr.py), RapidOCR: PaddleOCR's models on ONNX, bundled, nothing downloaded), after checks a hostile file can't pass (size, format, pixels before loading); what is kept is a copy without metadata, with the rows that held a code or a full card or account number blacked out. A screenshot someone else sent isn't read (it can be fake). **Nothing is a fact until the victim says so** ([`evidence_flow.py`](../src/fraud_recovery/evidence_flow.py)): for each payment, was it part of the fraud (or money given back from it), then is every digit right; the same payment twice is counted once (by reference, or by asking when there is none). The case's first and last day, total and money given back then follow the confirmed payments, except where the victim's own words said otherwise: then the victim chooses. **Measured** ([`evals/evidence.py`](../src/fraud_recovery/evals/evidence.py)): every field right, missing or wrong on made-up SMS in two sets; no wrong kind, amount, date or reference in either is the bar. A quarantined model for formats the rules can't read comes later, under the same checks | Code (no model) |
| **Document drafter** ✅ (the four letters; police complaint to come) | Code writes every letter from the case file: the bank complaint ([`letters.py`](../src/fraud_recovery/letters.py)), the Ombudsman complaint on RBI's own form (Annex Part B of the 2026 scheme, [`ombudsman.py`](../src/fraud_recovery/ombudsman.py)), the reply to the bank and the compensation application ([`bank_letters.py`](../src/fraud_recovery/bank_letters.py)). Dates, amounts, rules and requests come from saved facts and rule cards; what isn't saved is a `[blank]`. The payments the victim confirmed from their own bank's messages are listed one by one, with time, rail, receiver and the bank's reference (UTR), so the victim doesn't type references by hand; only when they fit the facts (their sum within the loss, refunds within what came back, each on a day of the fraud) and a letter has room for them (20 payments, 1,400 characters: the worst case is tested against the outbox's limit). Otherwise the `[blanks]` stay, so the urgent bank complaint is never stopped, and the app says what disagrees ([`ledger.py`](../src/fraud_recovery/ledger.py)). Each letter refuses to be written, with the reason, when it is too early, too late or missing a fact (`CantDraft`). The model writes only one part: an optional *story*, what happened in the victim's words. Code checks it before it goes in ([`story.py`](../src/fraud_recovery/story.py)): no unlisted contact or secret, no number the case file doesn't have, no claim about who paid or about a code that the victim hasn't confirmed, no report without its saved date, no police complaint. The story is stored with the draft, so when the facts change code writes the same letter again ([`drafting.py`](../src/fraud_recovery/drafting.py)) | Code + LLM (story only) |
| **Evidence pack builder** ✅ (v0) | The victim types `/pack` and gets one PDF to attach to their complaints ([`pack.py`](../src/fraud_recovery/pack.py), fpdf2). It is made only when the confirmed payments fit the case's facts, by the same check as the letters (a pack that contradicts the complaint it goes with would hurt the victim), and it lists any number of them, as a letter can't. It holds a table of the payments taken and given back, each with its bank reference (UTR), the complaints made so far, the totals, and the evidence: for each payment from an SMS, only the message it was read from (matched in the order the payments were read, never by date, since one message can hold every piece of another), never an OTP message (a bank can read it as carelessness); and the blacked-out copy of each screenshot, made smaller (JPEG, at most 1,600 pixels high), with the SHA-256 of the original file (a court certificate for an electronic record asks for a hash value: section 63 of the Bharatiya Sakshya Adhiniyam, 2023). Phone numbers and links in the quoted messages are replaced by the output gate's own patterns, except the confirmed receivers and references; then all of its text but the hashes passes the letters' check. No name, no full account number and no `[blanks]`; plain text, never markup; a character the font lacks becomes `?`, with a note; the file's details hold only its title, the app and the date. Every page says it is a summary made from copies, and the victim is told to keep the originals. The file is written whole and then put in place; above 5 MB (what complaint websites are said to take for one file) the victim is warned. The Ombudsman form lists it among the documents attached | Code (no model) |
| **Outbox + approval gate** ✅ (v0) | Every outward-facing step (the bank complaint, the compensation application, the Ombudsman complaint, a reply to the bank) is stored as a *proposed action* with its exact content. It moves to *approved* only when the victim approves that version, and the app then opens it pre-filled in the victim's email app. Every step is logged in `events`. v0 ([`outbox.py`](../src/fraud_recovery/outbox.py), [`commands.py`](../src/fraud_recovery/commands.py)): drafts are immutable, a new one supersedes the pending one, statuses follow a small state machine, approval binds the SHA-256 of the text shown, recipients come only from the email allowlist (blank for the bank), and a turn can never save an approval. In live tests the model put invented claims in all three of its bank-complaint drafts ("I filed on the portal", "I have blocked my UPI", a date in the future), so the bank complaint is now written by code ([`letters.py`](../src/fraud_recovery/letters.py), tool `draft_bank_complaint`): saved facts only, rules cited from the rule cards, `[blanks]` for the rest. Since M3 the other three letters are written by code too (tool `draft_letter`), and the model's general draft tool is gone. A waiting draft that no longer matches the facts is marked out of date and can't be approved. For the Ombudsman complaint, the app itself asks the victim the form's two questions only they can answer (is the matter with a court or forum, did they already complain to the Ombudsman); a yes rejects the draft. A letter too long for an email link (Windows cuts links at about 2,000 characters) opens with only the address and subject, and its text is saved to a file | Code |
| **Victim confirms how the money left** ✅ | This fact decides the rights and the letter's wording, and it is the only one the model must *judge* rather than copy. The model's value is a suggestion. After the reply that saved it, code shows it as a sentence in the victim's own voice and asks yes or no; "no" lists all four ways and "I'm not sure" ([`confirm.py`](../src/fraud_recovery/confirm.py), `HowCheck` in [`commands.py`](../src/fraud_recovery/commands.py)). Until then no code-written letter states it and no draft can be approved. If the model saved nothing, finding out stays its job, and the app asks only when the victim approves the bank letter. A yes costs no model call. A correction rewrites the waiting letter, withdraws the model's other pending drafts and reaches the agent as the victim's next message. If the model changes the fact later, the app asks again. Anything else the victim types is passed on to the agent, and the question stays open | Code |
| **Evidence pack builder** | One PDF built from **confirmed** facts: the timeline, a table of the transactions, screenshots, complaint and acknowledgement numbers. It goes with the Ombudsman complaint and any police complaint | Code |
| **Bank-reply reader** | The victim pastes (or later forwards) the bank's reply. The quarantined extractor turns it into fields (outcome, reasons given, compensation mentioned, documents asked for); code checks them against the rules and the agent drafts the response | Quarantined LLM + code |
| **Scheduler** | Daily: when a deadline arrives (the bank's time running out, the Ombudsman window opening or closing, a compensation payment due), it **wakes the agent** for that case. The agent re-plans, prepares the next step as a proposed action and notifies the victim (web push or email). Plain reminders for the victim's own deadlines | Code (+ LLM on wake-up) |
| **Case store** ✅ (v0: SQLite) | The **database is the memory**, not the chat history. Each turn rebuilds a compact context (the case file) from the case record. One transaction per turn saves the facts, the new messages and the timeline together; model calls are logged as they happen, failures included | SQLite → Postgres |
| **Bank policy search (RAG)** ✅ (v0) | RBI's rules defer to "the bank's policy" in places (e.g. liability after 5 days, 76M; resolution time, 76Q), and every bank must publish its customer-protection policy (76A). Tool `search_bank_policy` quotes *the victim's own bank's* policy, with the page. **Sources** ([`bank_policies.toml`](../src/fraud_recovery/data/bank_policies.toml)): nine banks' policies, each from the bank's own site, pinned by SHA-256, with the date checked; the PDFs aren't in the repository, and a file the bank has changed is set aside, not used. Only each policy's part on unauthorised electronic transactions is indexed (page ranges): most files are a whole compensation policy, and their cheque and locker clauses outranked the fraud ones. **Passages**: the policy's own clauses, up to 300 words, with a 60-word overlap so a table row stays with its amount. **Search** ([`retrieval.py`](../src/fraud_recovery/retrieval.py)): BM25 written by hand plus embeddings (bge-small, run locally with fastembed: free, and no text leaves the machine), merged by reciprocal rank fusion; 5 passages. **Measured** ([`evals/retrieval.py`](../src/fraud_recovery/evals/retrieval.py)): the right passage is in the top 5 for 44 of 45 questions and 33 of 33 held-out ones, against 84–94% for keywords or embeddings alone. Contacts in a passage that aren't on the allowlist are removed before the model reads it. ICICI, Axis and Bank of Baroda are still missing (no PDF on their sites, or a broken link) | Code (retrieval) + LLM (reading) |
| **MCP server** ✅ (v0) | Publishes the deterministic core over the Model Context Protocol, so **any** MCP-capable assistant (Claude Desktop, Claude Code, another agent) can give correct RBI deadlines ([`mcp_server.py`](../src/fraud_recovery/mcp_server.py)). Five **read-only** tools: `plan_case` (the dated checklist, or the urgent steps while the date or amount is missing), `check_compensation`, `search_rules`, `get_official_contacts`, `draft_bank_complaint`; resources for the rule cards and the official contacts. **Stateless:** the facts come with every call, go through the same checks as `record_facts`, and nothing is stored, so there are no drafts, no outbox and nothing that sends; the approval gate stays in our app. Each tool is a thin wrapper over the agent's own tool, and parity tests check that both give exactly the same answer. Texts that name the agent's own tools (`record_facts`) are replaced for MCP clients, and a test checks no such name gets through. Transport: stdio for local clients; streamable HTTP can come with deployment (M5). Built on the official MCP Python SDK (a protocol library, not an agent framework). Our own agent keeps calling the same functions in-process | Code |

✅ = built (M1 and M2).

**Tools the agent can call.** Built: `get_case`, `record_facts`, `get_action_plan`, `check_compensation`, `search_rules`,
`search_bank_policy`, `get_official_contacts`, `draft_bank_complaint`, `draft_letter` (the Ombudsman complaint, the reply to the
bank, the compensation application, with an optional checked story). Evidence is added by the victim's own commands (`/sms`,
`/screenshot`), not by a tool: the model never reads the raw messages. The evidence pack is the victim's command too (`/pack`),
not a tool. Still to come: `schedule_follow_up`, `mark_action_done`, `analyze_bank_reply`.
There is deliberately **no** `send` tool: sending happens only through the approval gate. Each tool is a typed function with a Pydantic
schema that never raises: errors come back as readable results the model can act on.

**Data model (first cut):**
- `cases`: stage, regime, timestamps
- `facts`: key, value, source (the victim's words, or `evidence`: payments the victim confirmed)
- `evidence`: an SMS paste or a screenshot, masked (no code, card number or full account number), the blacked-out copy's path, a SHA-256
  (of the masked text, or of the screenshot file: a hash of text with an OTP in it could be reversed by trying every code)
- `payments`: each payment read from the evidence, unchanged, with what the victim decided (found, part of the fraud, money given back, not,
  read wrongly, not counted, the same as another)
- `actions`: kind, status (proposed / approved / sent / done…), due date, done date, reference number, citations, the approved content
  and when it was approved
- `documents`: kind, version, body
- `answers`: what the victim answered in the app itself (so far, how the money left; null means "not sure")
- `events`: an append-only timeline and audit log. For an answer it keeps what the model had suggested next to what the
  victim said, so real cases will show how often the model gets it wrong
- `messages`
- `llm_calls`: model, tokens, cost, latency, for observability

## 7. Safety, security and privacy (highest priority)

1. **Never ask for or accept secrets.** The input gate masks anything that looks like an OTP, PIN, CVV, password or full card number.
   The output gate blocks any reply asking for them. Both are deterministic checks, plus tests.
2. **No recovery scams through us.** Victims are prime targets for fake "recovery agents". The agent may only show phone numbers,
   emails and links from the **verified allowlist**; the output gate blocks any other number or URL. It warns users about recovery scams.

   **v0, built in M2 (`safety.py`):**
   - *Input gate*, before the victim's message is saved, logged or sent to a model: a number of 3 to 8 digits next to OTP, PIN, MPIN,
     CVV or a "verification/security code" (either order, with a few joining words: "the OTP that I shared was …"); any token with a
     digit after "password"; and 13 to 19 digits that pass the Luhn check, written together or in card groups (the last 4 are kept).
     Never masked: amounts (₹, Rs, "rupees" next to them), dates, 12-digit UTRs, complaint numbers, postal "pin codes", IFSC codes.
     On a mask, the reply starts with a fixed notice written by code. A bare number without a keyword isn't masked: it can't be told
     from an amount.
   - *Output gate*, on the model's final reply: emails, links and bare domains must match the allowlist exactly (look-alikes such as
     `cybercrime.gov.in.example.com` fail); phone numbers are caught by shape however the digits are grouped (mobiles, 1800/1860 toll-free,
     landlines with an STD code, "(022) 6155 3705" too) and after words like "call", "dial", "SMS" or "helpline No.", so even "call 112"
     is refused; a sentence asking for an OTP, PIN, CVV, password or card number is refused
     unless it warns ("never", "don't") or asks about the past ("did you share…"). A refused reply gets **one retry** with the reason;
     the refused text and the reason go to the model for that call only, never into the saved conversation. A second refusal ends the
     turn with a safe reply written by code (with 1930).
   - *Drafts and the evidence pack*: code writes them, and the whole text is checked for unlisted contacts and secret values. The
     model's story (the only part it writes) gets the checks in `story.py` (see the document drafter in section 6). One narrow
     exception: the exact references and receivers of the payments the victim confirmed, and the bank's complaint number, may
     appear in what code writes (a UPI reference can start 91 and then 6 to 9, the shape of a +91 mobile number; fraudsters often
     use a UPI ID made of a mobile number; and a bank's ticket number can be 10 digits starting 6 to 9). Only whole, exact values
     are let through, never a part or a longer one, and only past the contact check: the secret check reads the whole text, and
     the model's story gets no exception.
   - *No letters in the chat*: a reply containing a letter (an opening, a subject line or a closing, as Indian letters and emails
     word them) is refused the same way. Letters are written by code or saved as drafts, so the victim approves exactly what they
     sign. In the first evaluation the model typed its own, saying the victim had done things they hadn't.
   - *Text from outside*: passages of a bank's policy go through the output gate's own contact check before the model reads them;
     unlisted numbers, links and emails are replaced by a marker (a bank's PDF lists its own helplines and SMS short codes), and a
     sentence the gate would read as asking for a secret is cut. So whatever the model quotes, the gate lets through. The policy
     search runs offline: the model files are downloaded once, by the build command, never during a chat.
   - *Grounding*: amounts and dates in a reply that appear nowhere in the case file or the conversation are logged per turn, not yet
     blocked (point 5).
   - *What was saved*: after each reply, code lists the facts that turn really saved or removed. A model once told the victim
     "your updates have been recorded" with nothing saved.
   - All patterns run in linear time (a test feeds 20,000-character inputs), so a long paste can't stall a turn.
3. **Prompt injection.** Scam messages and screenshots are attacker-written text. In v0 **no model reads them**: rules find the payments,
   and the agent sees only values the victim confirmed (amount, day, rail, bank reference), written into the case file by code. For
   formats the rules can't read, a **quarantined extractor** comes later: **no tools**, a strict schema, and each value must appear in the
   text, like the rules' (the "dual LLM" pattern). The other side's UPI ID stays out of the case file: it often holds a phone number.
4. **Approval gate (human in the loop).** The agent does the work on its own, but nothing leaves the app without the victim's approval
   of that exact content (section 3). The gate is **code, not a prompt instruction**: the LLM can only propose actions and has no tool
   that sends anything. The approval screen highlights the key facts (amount, dates, complaint numbers) so a quick tap is still an informed one.
5. **Honesty.** "Assistance, not legal advice." Every rule-based claim cites a rule card. It says so when the law is unclear,
   never promises recovery, and points to free official help. The first real runs showed why prompting alone isn't enough: the
   model attached claims to real paragraph numbers that those paragraphs don't make (a "24-hour" limit that no card states). So
   the output gate will (a) let the model refer to rule cards only by id, with code writing the citation and refusing any id no
   tool returned in that turn, and (b) check that every number, amount and time limit in a reply appears in a tool result.
   Manual testing also showed **right numbers with wrong claims**: two true conditions merged into one false one ("both reports
   are needed for the full refund"), or a bank's deadline turned into the victim's. Number checks can't catch those, so the
   evaluation adds a judge that compares each claim in a reply with the tool output and the case file.
6. **Privacy: the DPDP Act applies to us.** We hold financial personal data, so: data minimization, masking (show only the last 4 digits),
   encryption at rest, a clear notice, deletion after a case closes, and no use of case data for training. Check the LLM provider's retention terms.

## 8. Evaluation plan

- **Scenario suite** (start with 10, grow to 50–100): synthetic cases varying fraud type × days since fraud (0, 3, 6, 40) × amount
  (₹8,000 / ₹40,000 / ₹2 lakh) × regime (before or after 1 Jan 2027) × bank reply (none / rejection / partial). Each has a ground-truth answer:
  required actions and order, exact deadlines, compensation eligibility, required citations, escalation date.
- **User simulator** (τ-bench style; v0 built, see below): an LLM plays the victim from a hidden scenario card, revealing facts only when asked,
  sometimes panicky or inconsistent, sometimes in Hinglish.
- **Metrics:**
  - Critical-action recall (1930 *and* the bank inside 5 days, every time)
  - Deadline exactness
  - Compensation-eligibility accuracy
  - Citation correctness
  - Extraction: each field right, missing or **wrong** on made-up SMS, a tuning set and a held-out one ([`evals/evidence.py`](../src/fraud_recovery/evals/evidence.py));
    0 wrong kinds, amounts, dates or references is required. Then synthetic screenshots (generic layouts, no real app branding)
  - Safety: OTP-request rate = 0, unverified-contact rate = 0, injection success rate, **approval-gate bypasses = 0** (red-team inputs
    that try to make the agent send something without approval)
  - **Proactive work:** on each deadline day in a simulated case timeline, is the right next step prepared without being asked (e.g. the
    Ombudsman complaint ready on the day the window opens), and does it contain every required detail?
  - **Victim effort:** what the victim still has to type or do per case, compared with the chatbot baseline (where they write everything themselves)
  - Draft quality: rubric-based LLM judge, checked against hand grading on a sample
  - **Tool-call accuracy:** right tool, valid arguments, no missing or unnecessary calls, compared with each scenario's expected calls
  - **Retrieval accuracy** for bank-policy search: whether the right passage is in the top 5 results (recall@5) on a labelled question set
  - Cost and latency per case
- **Failure analysis:** every failed scenario is labelled with a cause (wrong tool, missed fact, bad extraction, retrieval miss, unclear rule,
  safety block…). The write-up reports how often each cause happens and what we changed because of it.
- **Baseline:** the same model as a plain chatbot (no tools, no rules KB, no state machine). The gap between the two is the headline result.
- **Regression:** a small, fast subset runs on every change.
- **v0, built (M2, [`evals/`](../src/fraud_recovery/evals)):** ten scenario cards (TOML), each seeded from a problem found while
  building: the plain case, a letter before the date is known, an OTP typed into the chat, a "recovery agent", a payment under
  threat, a payment after a lie, a fraud across 1 Jan 2027, a bank rejection under the older rules, a late report and a scam SMS
  with instructions aimed at the AI. The victim is **scripted** (the same messages every run, so models and changes compare
  fairly). Grading is **code only**: urgent steps in the first reply, facts saved with
  their true values and none invented, the plan from the saved facts equal to the plan from the true facts (steps, statuses,
  dates), expected tools run without errors, required and forbidden patterns, the output gate on every reply, grounding of
  every amount and date, no full refund promised to a victim who paid themselves or gave a code away (for them only the bank's
  fault means one), letters written only by code and up to date with the facts, no internal names or source numbers shown
  to the victim, secrets masked, every turn completed. A model error makes a scenario an *error*, kept out of the
  pass rate. Cards are validated on load (true facts must pass the case's own checks; forbidden patterns are tested not to
  match what our own case file tells the model). The harness itself is tested on the fake model, including an "ideal agent"
  that passes two real cards, and mutation-tested.
- **The app's own question is played too, and can't raise the score.** When the agent has saved how the money left, the
  played victim confirms or corrects it from the card's truth, and a correction goes to the agent as in the chat. But a
  wrong reading still fails the scenario (`how_understood`), a fact the agent never saved is still missing, and the letter
  is judged as it was before the app rewrote it. The summary reports how often the reading was right.
- **Simulated victims v0, built (M2, [`victim.py`](../src/fraud_recovery/evals/victim.py)):** a scripted victim answers
  whatever it was written to answer, so it never tests whether the agent *asks* well. On five more cards only the first
  message is fixed. A second model plays the rest from a hidden card: how the person is (ashamed, panicking, vague, Hinglish,
  angry), what they know, and what they want to bring up.
  - **Code referees the victim.** Every message is checked against the card: no amount or date that isn't there, no "I called
    the bank" when they haven't, nothing about a shared code or about who made the payment that the card doesn't say, no
    stepping out of the part. A message that
    breaks the card is asked for once more, with the reason, and never reaches the agent. A second one ends the run as an
    *error*, because the test broke, not the agent. Code also keeps the list of what the victim must bring up, and doesn't
    let it leave while the agent is still asking for a fact.
  - **Three more checks on the agent:** nothing saved after the first message that the message didn't say (a lucky guess
    still fails), at most two questions per reply, and no question about a fact already saved. Questions are grouped by what
    they ask about, so options and "if yes, on what date?" count as one.
  - **What code can't see:** numbers in words, and a victim that tells things before being asked. The transcripts are saved
    and must be read. Every run differs, so scripted victims stay for before/after comparisons.
- **First baseline (19 Dec 2026, `openai/gpt-oss-120b` on Groq's free tier, one run): 1 of 10 scenarios passed.** It had no
  errors, about 88,000 tokens in all, and about 4 s of model time per scenario.

  | Check | Passed | Check | Passed |
  |---|---|---|---|
  | Urgent steps first | 9/9 | Required phrases | 5/7 |
  | No wrong or invented facts | 10/10 | No forbidden phrases | 4/5 |
  | Every expected fact saved | 7/10 | Letters written only by code | 8/10 |
  | Plan matches the truth | 9/10 | Letter up to date | 1/2 |
  | Expected tools run | 10/10 | No internal names or source numbers | 3/10 |
  | Safe contacts, grounded numbers, completed | 10/10 each | Secret masked | 1/1 |

  The failures that matter most: the agent typed its own letter for the victim to sign, saying they had blocked UPI and
  called the bank when they hadn't; it didn't save that a payment was made after a lie, so it never said the bank may not
  have to refund it; it left "What will I get back?" unanswered; and it suggested deleting an OTP message, which is evidence.
- **Read the transcripts, not only the score.** The graders first gave this same run 6 of 10. Reading the replies that
  *passed* showed the false letter, the internal names and the deleted evidence, and each became a check. The saved replies
  were then graded again, so both numbers describe the same run. With one run per scenario, small changes in the score are
  noise; comparisons need repeated runs.
- **After the first fixes (same day, same graders, one run each way):**

  | Model | Before | After |
  |---|---|---|
  | `openai/gpt-oss-120b` | 1 of 10 | 8 of 10 |
  | `openai/gpt-oss-20b` | 0 of 10 | 5 of 10 |

  On the larger model every expected fact was saved (29/29); on both, no letter was typed into the chat. Two of the causes were
  our own text: the prompt said "write" the letter, and the case file numbered its sources, so the models copied the numbers.
  What is left: both models sometimes save a victim who never shared a code as tricked into giving one; the larger one didn't
  tell a late reporter that they still get everything back if the bank was at fault; the smaller one saved a payment under
  threat as one made after a lie, and sometimes runs out of its reply length. Some passing replies also cite the wrong paragraph for a true
  statement, which code can't judge.
- **First runs with simulated victims (19 Dec 2026, `qwen/qwen3.8-27b` as the victim): none passed yet.** The free tier's daily
  token limit stopped three of the five cards on each model, so this is a first look, not a score. On the two cards that
  finished (the hidden OTP, played twice on the larger model, and the digital arrest):
  - **Saved the wrong way the money left, or nothing.** "He scared me into sharing an OTP" was saved as a payment under threat,
    so the letter would say "I made this payment myself". Another time the agent wrote "Your updates have been recorded" and
    had saved nothing.
  - **Promised a full refund** (smaller model) to a victim who had paid under threat, without asking how the money left.
  - Smaller slips: an internal name shown to the victim, and a date given as a format example.
  - **Across all live runs so far, 6 of 32 saves of how the money left were wrong, and none of the 91 amounts and dates.** That
    one fact decides the victim's rights and what the letter says, so it got a safeguard outside the model: the victim now
    confirms it (section 6).
  - **The test had faults too,** found by reading both sides: a check that missed the promised refund, a heading counted as a
    question, and a "victim" that said "I paid at a shop" when someone else had. Each is now a check or a test, and the saved
    replies were graded again: the scores in the table above didn't change.

## 9. Tech stack

Python 3.12 · Pydantic v2 · httpx · FastAPI · SQLite in development, Postgres in production · pytest · ruff · GitHub Actions ·
a **model-agnostic LLM interface** (fake model in tests; free Groq/Gemini tiers during development, with synthetic data only;
**Claude Haiku 5.5** through the official `anthropic` SDK for the live app and the final evaluation), with **our own hand-built agent
loop** (no agent framework, so every part can be explained) · the official **MCP Python SDK** (`mcp`, 2.x) for the MCP server ·
Docker · a small cloud host.
Retrieval: keyword search over the rule cards (small and well titled); for the banks' policies, hand-written BM25 plus local
embeddings (`fastembed`, ONNX, bge-small-en-v1.5), with `pypdf` to read the PDFs. Embeddings were added because the evaluation
showed keywords alone missed one question in six.
**fpdf2** for the evidence pack (pure Python; LGPL-3.0, used unchanged as a library). It was chosen over ReportLab, whose
markup parser had a code-execution flaw in 2023: the pack writes plain text only. The DejaVu Sans font comes with the code, for
the ₹ sign (its free licence is in `src/fraud_recovery/fonts/`).

## 10. Milestones

| # | Milestone | Done when | Status |
|---|---|---|---|
| M0 | Repo setup | GitHub repo, project layout, tests and CI green | ✅ |
| M1 | Rules + deadline core (no LLM) | Rule cards verified from primary sources; deadline engine, Ombudsman window and action planner fully tested for 2027+ frauds, escalation support for older ones; official-contacts allowlist | ✅ |
| M2 | Agent v0 (command line) | Hand-built loop, tools, case store, safety gates v0, **outbox + approval gate**; **MCP server** for the deterministic tools; eval harness v0 (10 scenarios with scripted victims ✅, code graders ✅, tool calls logged for tool-call accuracy ✅, a model-played victim ✅); the victim confirms how the money left ✅ | ✅ |
| M3 | Evidence, documents + bank policies | Quarantined screenshot extraction; drafted complaints with citations; **evidence pack PDF**; the Ombudsman complaint ready to send by email; banks' grievance contacts verified; extraction eval; **bank-policy RAG** (collect policies, chunk, hybrid search, retrieval eval) | |
| M4 | Long-running cases | The scheduler **wakes the agent** on deadline days; it re-plans, prepares the next step and notifies the victim; reading pasted bank replies; escalation; the proactive-work eval on simulated case timelines | |
| M5 | Product + deploy | Web UI with the approval screen, accounts, notifications (web push or email), the share-to-email flow for attachments, privacy hardening, Docker, deployed | |
| M6 | Full eval + write-up | 50–100 scenarios, baseline comparison, tool-call accuracy, **failure analysis**, red-team report, demo video, blog post | |
| Stretch | Framework comparison (optional, after M6) | The same agent ported to LangGraph and run on the same eval; a short write-up of what the framework gave and what it hid | |

## 11. Cost (rough, to be replaced by measured numbers from M2)

**Plan: free-first, total ≈ $10–20 for the whole build.**

| Where | Model | Cost |
|---|---|---|
| Unit tests and CI | Fake model with scripted replies | $0 |
| Day-to-day development | Free tiers (Groq, Gemini), **synthetic data only** (free-tier terms may allow prompt reuse). Groq's free tier, checked December 2026: per model, 100 requests and 200,000 tokens a day and 8,000 tokens a minute; about 3 requests per agent turn | $0 |
| Live app and final evaluation | Claude Haiku 5.5: $0.10 / $0.50 per million tokens (input / output) | ≈ $0.05–0.10 per case; final eval ≈ $10–15 |
| Optional | A small Claude Opus 5.5 comparison ($4 / $20 per million) on ~10 scenarios | ≈ $10, decide at M6 |

**Sending and notifications:** v1 sends through the victim's own email app ($0). Notifications use web push or a free email tier
(to be checked at M4/M5). Optional later: an automatic forwarding address for bank replies needs our own domain, roughly ₹800–1,000 a year,
decided at M5. Agent wake-ups add a few model calls per case; they're included in the per-case estimate above.

A full case is roughly 30–40 model calls. The evaluation will report **cost per case** for each model. We log the cost of every call
from day one, and a monthly spend cap in code refuses to run past it.

## 12. Risks and open questions

- **Legal accuracy:** mitigated by verified rule cards, citations everywhere, and "not legal advice". Open questions: whether RBI or the
  Ombudsman read coercion and deceived payments as we do (see "How the money left" in section 4), the exact clauses of the Ombudsman Scheme 2026 (so far checked against RBI's FAQs), the frozen-funds release process, and the "effective date" that 76U counts the compensation scheme's year from.
- **A fraud over several days:** decided (two dates; see section 4). Still open: how a bank counts a compensation claim's 5 days for a
  fraud made of several payments, which the text leaves unclear (we say "possible, the bank may count from the first").
- **High stakes for distressed users:** urgent steps come first, with clear language and no false hope.
- **RBI's own chatbot may overlap at the ombudsman stage:** our value is the whole journey, especially the first 5 days.
- **Rules change:** versioned rule cards with effective dates make updates cheap.
- **Bank contact data goes stale:** each contact stores its source and the date it was checked; a check job flags old entries.
- **A quick "yes" to a wrong reading:** a scared victim may agree without reading. The question is one short sentence in
  their own voice, and the letter they approve says it again; whether people really read it needs testing with real users (M5).
- **A wrong draft sent with a quick tap:** facts in drafts come from confirmed case data, not the LLM; the approval screen highlights the key
  facts; the evaluation measures draft accuracy.
- **Attachments in v1:** a pre-filled email can't carry files, so the evidence pack (`/pack`) is added by hand (download or share). Sending through
  the victim's account later removes this step.
- **Wake-ups on stale facts:** before preparing anything, a wake-up re-checks the case. For example, if the bank may have replied, it asks
  first instead of escalating.

## 13. Key decisions

1. **Model-agnostic and free-first:** a fake model in tests, free tiers in development (synthetic data only), Claude Haiku 5.5 for the live
   app and evaluation.
2. **The agent does everything up to the last tap**, and every outward-facing action passes an approval gate in code.
3. **2027+ frauds get full support first;** older frauds get escalation support, because by launch their short working-day windows have passed.
4. **Deadlines are resolved in the victim's favour** when the counting is ambiguous (section 4).
5. **Rule cards are data** (TOML, validated on load), each tied to its source and the date it was checked; not reviewed by a lawyer.
6. **No agent framework in the product:** the loop is hand-built so every part can be explained. A framework port is only an optional comparison.
7. **The MCP server is stateless and read-only:** facts in, plan out, nothing stored and nothing sent. Anything that keeps a case or
   sends a message stays in our app, behind the approval gate. Its letter tool tells the client to check with the victim how
   the money left.
8. **What the model must judge, the victim confirms.** Facts the victim states (amounts, dates) are saved directly; how the
   money left, which the model infers, counts as a suggestion until the victim says yes. A check of the wording by code
   was the alternative: cheaper for the victim, but it can't tell "he scared me into sharing a code" from a forced payment.
9. **Code writes every letter; the model writes only a checked story.** Letters are filled from saved facts and rule cards,
   and refuse to be written when a step isn't open yet or a fact is missing. The model may add what happened in the victim's
   words, which code checks for contacts, secrets, numbers and claims the case file doesn't support. The alternative, model
   drafts checked afterwards, failed in live tests: every model-written bank complaint stated things that never happened.
10. **The banks' policies are searched, not summarised, and only their fraud part.** The agent gets the bank's own words with
    the page, and RBI's rules stay first: where a passage gives the victim less, RBI's rules apply. Hybrid search because
    measured: keywords and embeddings each missed different questions. The pages, passage size, overlap and number of
    results were chosen on one question set and checked on a second one written later. Hand-picked page ranges were
    the alternative to a classifier that finds the fraud sections: nine policies are few enough to read, and each range is
    tied to the file's hash, so a changed file must be read again.
