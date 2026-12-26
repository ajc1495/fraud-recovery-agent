"""The payments the victim confirmed, as the letters (and later the evidence pack) show them.

The evidence reader (evidence.py) reads payments from the victim's own messages, and the victim
confirms each one (evidence_flow.py): part of the fraud or money back, and every detail right.
This module gathers the confirmed ones and checks, before any letter lists them, that they fit
the case's facts. A letter that says "Amount lost: ₹5,000" and lists a ₹9,500 payment, or a
pack that disagrees with the complaint it goes with, makes the victim look unreliable. So:

- when they fit, a letter lists each payment with its time, rail, receiver and the bank's
  reference, and the victim no longer types 12 digits by hand (where a wrong digit comes in);
- when they don't, letters keep their [blanks], so the urgent bank complaint is never stopped,
  and `disagreements` says what to fix, in words the victim and the model can act on.

The values the output gate would refuse by their shape (a reference starting 91 then 6 to 9
looks like a phone number; so does a UPI ID made of a mobile number) are allowed in a letter only
as these exact values, the ones the victim checked (`Ledger.values`, safety.check_account).
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, time
from decimal import Decimal
from typing import Any

from fraud_recovery.case import Case
from fraud_recovery.deadlines import format_day
from fraud_recovery.evidence import Kind, Payment, Rail, Recorded, Status
from fraud_recovery.planner import format_inr


@dataclass(frozen=True)
class Entry:
    """One confirmed payment: its id ("p1"), the evidence it was read from ("e1"), the payment."""

    id: str
    evidence: str
    payment: Payment

    @property
    def amount(self) -> Decimal:
        assert self.payment.amount is not None  # a ledger holds only payments that have one
        return self.payment.amount

    @property
    def on(self) -> date:
        assert self.payment.on is not None
        return self.payment.on


@dataclass(frozen=True)
class Ledger:
    """The confirmed payments: those taken by the fraud, and the money given back, earliest
    first. Every entry has its amount and date (`ledger` makes sure)."""

    taken: tuple[Entry, ...]
    back: tuple[Entry, ...]
    unusable: tuple[str, ...] = ()  # ids of confirmed payments with no amount or no date

    @property
    def total_taken(self) -> Decimal:
        return sum((e.amount for e in self.taken), Decimal(0))

    @property
    def total_back(self) -> Decimal:
        return sum((e.amount for e in self.back), Decimal(0))

    def values(self) -> frozenset[str]:
        """The exact identifiers a letter may show although the output gate would refuse their
        shape: each payment's bank reference and the other side's UPI ID, as the victim checked
        them. Nothing else: a model's text gets no such exception."""
        found: set[str] = set()
        for entry in (*self.taken, *self.back):
            for value in (entry.payment.reference, entry.payment.other_upi):
                if value:
                    found.add(value)
        return frozenset(found)


def ledger(records: Iterable[Recorded]) -> Ledger | None:
    """The payments the victim confirmed, or None if there are none."""
    taken: list[Entry] = []
    back: list[Entry] = []
    unusable: list[str] = []
    for record in records:
        if record.status not in (Status.FRAUD, Status.BACK):
            continue
        if record.payment.amount is None or record.payment.on is None:
            unusable.append(record.id)  # never confirmed by the flow; kept out if it ever is
            continue
        entry = Entry(id=record.id, evidence=record.evidence, payment=record.payment)
        (taken if record.status is Status.FRAUD else back).append(entry)
    if not taken and not back and not unusable:
        return None
    return Ledger(taken=_in_order(taken), back=_in_order(back), unusable=tuple(unusable))


def _in_order(entries: list[Entry]) -> tuple[Entry, ...]:
    def key(entry: Entry) -> tuple[date, time, int]:
        return (entry.on, entry.payment.at or time.min, int(entry.id.lstrip("p") or 0))

    return tuple(sorted(entries, key=key))


def disagreements(found: Ledger, known: Mapping[str, Any]) -> list[str]:
    """Where the confirmed payments and the case's facts disagree; empty when they fit. Facts
    the case doesn't have yet can't disagree: the letter leaves them as [blanks]."""
    problems = [
        f"payment {pid} has no amount or date, so it can't be listed" for pid in found.unusable
    ]
    lost: Decimal | None = known.get("gross_loss_inr")
    if found.taken and lost is not None and found.total_taken > lost:
        problems.append(
            f"the payments you confirmed as the fraud add up to {format_inr(found.total_taken)}, "
            f"more than the {format_inr(lost)} your case says was lost"
        )
    recovered: Decimal | None = known.get("recovered_inr")
    if found.back and recovered is not None and found.total_back > recovered:
        problems.append(
            f"the money back you confirmed adds up to {format_inr(found.total_back)}, more than "
            f"the {format_inr(recovered)} your case says came back"
        )
    first: date | None = known.get("transaction_date")
    if first is not None:
        last: date = known.get("last_transaction_date") or first
        for entry in found.taken:
            if not first <= entry.on <= last:
                days = format_day(first) if last == first else _days(first, last)
                problems.append(
                    f"payment {entry.id} is dated {format_day(entry.on)}, and your case says the "
                    f"fraud was on {days}"
                )
    if known.get("credit_card") is False:
        for entry in found.taken:
            if entry.payment.credit_card:
                problems.append(
                    f"payment {entry.id} was made with a credit card, and your case says no "
                    "credit card was used"
                )
    return problems


def _days(first: date, last: date) -> str:
    return f"{format_day(first)} to {format_day(last)}"


# How many payments a letter lists, and in how many characters. A letter's body has a limit
# (outbox.Draft, 6,000 characters): the longest letter without a list, the Ombudsman form with
# an 800-character story, is about 4,000, and a fraud can have dozens of payments (80 of them
# made the bank complaint fail). test_ledger writes the worst case to show it still fits.
MAX_LISTED = 20
LIST_CHARS = 1_400


def fits_a_letter(found: Ledger) -> bool:
    """Whether a letter has room to list these payments, one per line."""
    entries = (*found.taken, *found.back)
    size = sum(len(entry_line(entry)) + len("20. \n") for entry in entries)
    return len(entries) <= MAX_LISTED and size <= LIST_CHARS


def for_letters(case: Case) -> Ledger | None:
    """The confirmed payments a letter may list: None when there are none, when they don't fit
    the facts a letter states, or when there are too many for a letter (the letter then keeps
    its [blanks])."""
    found = ledger(case.payments)
    if found is None or disagreements(found, case.letter_facts) or not fits_a_letter(found):
        return None
    return found


def too_many(case: Case) -> int | None:
    """How many confirmed payments there are, when they fit the facts but are too many for a
    letter to list; None otherwise."""
    found = ledger(case.payments)
    if found is None or disagreements(found, case.letter_facts) or fits_a_letter(found):
        return None
    return len(found.taken) + len(found.back)


def for_pack(case: Case) -> Ledger | None:
    """The confirmed payments an evidence pack may hold (pack.py): None when there are none or
    when they don't fit the case's facts. Unlike a letter, a pack can list any number."""
    found = ledger(case.payments)
    if found is None or disagreements(found, case.letter_facts):
        return None
    return found


def letters_problems(case: Case) -> list[str]:
    """Why the letters don't list the confirmed payments; empty if they do or there are none."""
    found = ledger(case.payments)
    return [] if found is None else disagreements(found, case.letter_facts)


# ------------------------------------------------------------------ the lines a letter shows


def clock(at: time) -> str:
    """10:42 PM, 9:05 AM."""
    return f"{at:%I:%M %p}".removeprefix("0")


def reference_text(payment: Payment) -> str:
    """The bank's reference, named as banks name it, or a [blank] to fill in."""
    if payment.rail is Rail.CARD or (payment.rail is None and payment.card is not None):
        if payment.reference:
            return f"reference {payment.reference}"
        return "reference [from your card statement or app]"
    if payment.reference:
        return f"UTR {payment.reference}"
    return "UTR [from your bank statement or app]"


def entry_line(entry: Entry) -> str:
    """One payment for a letter: "26 Dec 2026 at 10:42 PM: ₹9,500 by UPI to ramu@ybl, UTR
    612345678901"."""
    payment = entry.payment
    when = format_day(entry.on)
    if payment.at is not None:
        when += f" at {clock(payment.at)}"
    what = format_inr(entry.amount)
    if payment.kind is Kind.REVERSAL:
        what += " reversed or refunded"
    if payment.card is not None:
        card = {True: "credit card", False: "debit card"}.get(payment.credit_card, "card")
        what += f" by {card} ending {payment.card}"
    elif payment.rail is not None:
        what += f" by {payment.rail}"
    side = payment.other_upi or (
        f"account ending {payment.other_account}" if payment.other_account else None
    )
    if side is not None:
        what += f" {'from' if payment.kind in (Kind.CREDIT, Kind.REVERSAL) else 'to'} {side}"
    return f"{when}: {what}, {reference_text(payment)}"


def own_account(found: Ledger) -> str | None:
    """The end of the victim's account the fraud's payments left from, if they all show the same
    one; None otherwise (two accounts, or none shown)."""
    accounts = {e.payment.account for e in found.taken}
    if len(accounts) == 1 and (account := accounts.pop()) is not None:
        return account
    return None


def own_card(found: Ledger) -> str | None:
    """The same for the card, in a credit-card fraud."""
    cards = {e.payment.card for e in found.taken}
    if len(cards) == 1 and (card := cards.pop()) is not None:
        return card
    return None
