"""The one part of a letter the model writes: what happened, in the victim's words.

Code writes every letter from the case file (letters.py, ombudsman.py, bank_letters.py): the
dates, the amounts, the rules, what is asked for. What code can't write is the victim's own
account: how the fraud happened, or why they disagree with the bank's reply. A model writes that
part, and it is the riskiest text in the app: the victim signs it, and in live tests the model's
letters said things that never happened ("I have filed a complaint on the cybercrime portal").

So the story is checked before it goes into a letter, and refused with the reasons if:

- it is too short or too long, or is a whole letter (code writes the rest);
- it has a contact that isn't on the official list, asks for a secret, or contains one;
- it has a number the case file doesn't have (a [blank] is fine): amounts, dates and times are
  facts, and facts come from the case file, or from the payments the victim confirmed when the
  letter lists them (ledger.py);
- it says who made the payment, or whether a code was given, in a way the victim hasn't
  confirmed in the app (confirm.py: an unconfirmed reading allows no such claim);
- it says the fraud was reported somewhere, and the case file has no date for that, or that a
  police complaint was made (the case file has no fact for one).

Then the victim reads the whole letter before approving it. The checks are patterns (claims.py),
so they can miss a claim made in other words: that is what the victim's reading is for.
"""

from datetime import date
from decimal import Decimal

from fraud_recovery import claims
from fraud_recovery.case import Case
from fraud_recovery.deadlines import MoneyLeft, format_day
from fraud_recovery.ledger import clock, for_letters
from fraud_recovery.outbox import without_blanks
from fraud_recovery.planner import format_inr
from fraud_recovery.safety import check_account, has_letter, plain_text

MIN_CHARS = 20
MAX_CHARS = 800
_PAID_THEMSELVES = (MoneyLeft.PAID_UNDER_THREAT, MoneyLeft.PAID_AFTER_DECEPTION)
_SOMEONE_ELSE = (MoneyLeft.TAKEN_WITHOUT_VICTIM, MoneyLeft.CREDENTIALS_TRICKED)


def check_story(story: str, case: Case) -> list[str]:
    """What is wrong with a story, in words the model can act on; empty if it may go in."""
    text = plain_text(story).strip()
    if len(text) < MIN_CHARS:
        return [f"is too short (at least {MIN_CHARS} characters)"]
    problems = []
    if len(text) > MAX_CHARS:
        problems.append(f"is too long ({len(text)} characters; at most {MAX_CHARS})")
    if has_letter(text):
        problems.append(
            "is written as a letter: write only what happened, in the victim's words (the app "
            "writes the greeting, the facts, the requests and the signature)"
        )
    problems += check_account(story)  # with its formatting marks: see check_account
    shown = without_blanks(text)
    if made_up := sorted(claims.numbers(shown) - allowed_numbers(case)):
        found = ", ".join(f"{number:f}".rstrip("0").rstrip(".") for number in made_up)
        problems.append(
            f"has numbers that aren't in the case file ({found}): leave them out, or leave a "
            "[blank] for the victim to fill in"
        )
    problems += _how_problems(shown, case)
    known = case.letter_facts
    for where in sorted(claims.says_reported(shown)):
        fact = "reported_to_bank_on" if where == "bank" else "reported_to_ncrp_on"
        if fact not in known:
            problems.append(
                f"says it was reported to {'the bank' if where == 'bank' else '1930'}, and the "
                f"case file has no {fact}"
            )
    if claims.says_police(shown):
        problems.append(
            "says a police complaint was made, and the case file has no fact for that: leave it "
            "out (the victim can add it before sending)"
        )
    return problems


def allowed_numbers(case: Case) -> set[float]:
    """The numbers a story may use: those of the facts a letter may state, of the confirmed
    payments the letter lists (amount, day, time, reference), and today's date."""
    told = ["1930", format_day(case.today)]
    for value in case.letter_facts.values():
        match value:
            case date():
                told.append(format_day(value))
            case Decimal():
                told.append(format_inr(value))  # as the letter shows it
            case str():  # the complaint number
                told.append(value)
    if found := for_letters(case):
        for entry in (*found.taken, *found.back):
            told += [format_inr(entry.amount), format_day(entry.on)]
            if entry.payment.at is not None:
                told.append(clock(entry.payment.at))
            if entry.payment.reference is not None:
                told.append(entry.payment.reference)
    facts = case.facts
    if facts is not None and facts.recovered_inr:
        told.append(format_inr(facts.net_loss_inr))
    return claims.numbers("\n".join(told))


def _how_problems(text: str, case: Case) -> list[str]:
    """Claims about who made the payment and about codes must match the victim's own answer."""
    how: MoneyLeft | None = case.letter_facts.get("how_money_left")
    if how is None:
        why = (
            "the victim hasn't confirmed how the money left: leave it out (the letter says it "
            "once they confirm it in the app)"
        )
    else:
        why = f"the victim confirmed how_money_left: {how}"
    found = []
    if claims.says_paid(text) and how not in _PAID_THEMSELVES:
        found.append(f"says the victim made the payment themselves, and {why}")
    if claims.says_did_not_pay(text) and how not in _SOMEONE_ELSE:
        found.append(f"says the victim didn't make the payment, and {why}")
    if claims.says_gave_a_code(text) and how is not MoneyLeft.CREDENTIALS_TRICKED:
        found.append(f"says the victim gave someone a code, and {why}")
    if claims.says_no_code(text) and how is not MoneyLeft.TAKEN_WITHOUT_VICTIM:
        found.append(f"says the victim gave nobody a code, and {why}")
    return found
