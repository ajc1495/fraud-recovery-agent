# fraud-recovery-agent

An AI case agent for victims of digital banking fraud in India (UPI, cards, net banking). It tells them what to do, in what
order and by when, prepares every complaint, and stays with the case until it closes.

> **Status: early development (milestone M0 of 6).** Not ready for real cases yet. When it is, it will be
> assistance, not legal advice.

## Why

- **Speed decides outcomes.** RBI's amended directions apply to transactions on or after 1 January 2027. Under them,
  a victim of a third-party breach pays nothing if they report to their bank within **5 calendar days**. Small-value victims can
  get one-time compensation (85% of the loss, capped at ₹25,000, for losses up to ₹50,000) only if they report to
  **1930 / cybercrime.gov.in and their bank** within 5 calendar days.
  ([RBI press release](https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=63011))
- Victims must juggle the 1930 helpline, cybercrime.gov.in, their bank and later the RBI Ombudsman, under stress, for weeks.

## How it works (planned)

- **Urgent steps first**, questions later.
- **The LLM proposes, the code disposes.** Deadlines, applicable rules and official contacts come from tested code and
  verified data, never from the model's memory.
- **The victim stays in control.** The agent prepares each complaint and turns every submission into a one-tap step.
  It never files anything on its own.
- **Safety:**
  - It never asks for OTPs or PINs.
  - It shows only verified official contacts.
  - It treats scam messages as untrusted data.
- **Measured:** a scenario benchmark with a simulated victim, compared against a plain-chatbot baseline.

## Roadmap

| Milestone | Scope |
|---|---|
| M0 | Repo setup |
| M1 | Rules and deadline engine |
| M2 | Agent v0 |
| M3 | Evidence and documents |
| M4 | Long-running cases |
| M5 | Web app and deployment |
| M6 | Full evaluation and write-up |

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
