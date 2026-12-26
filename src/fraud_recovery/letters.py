"""Letters written by code from the case file, so every fact in them is a fact the victim gave.

In live tests the model, asked to write the bank complaint, put invented claims in all three of
its drafts: "I have filed a complaint on the cybercrime portal" (the victim had only called
1930), "I have blocked my UPI", "I became aware of it on 4 Jan 2027" (a date in the future). The
victim sends the letter under their own name, so the bank complaint is now a template:

- each fact comes from the case (the dates, the amount, when it was reported and where);
- each rule is cited from a verified rule card, for the rules that apply to the fraud's date;
- anything the case doesn't know is a [blank] for the victim to fill in: their name and account
  number (the app doesn't collect them), the UTR, and any fact not saved yet;
- the payments the victim confirmed from their own bank's messages are listed one by one, with
  the bank's reference, when they fit the facts (ledger.py); otherwise the [blanks] stay.

So the letter can be drafted in the very first turn, even before the date is known, and drafted
again (replacing the old one) when the facts change. The model writes none of it, and how the
money left is in it only once the victim has confirmed it (see confirm.py).
"""

from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from typing import Any

from fraud_recovery.case import Case
from fraud_recovery.deadlines import (
    RESOLUTION_DAYS_CROSS_BORDER,
    RESOLUTION_DAYS_DOMESTIC,
    RESOLUTION_DAYS_OLDER_RULES,
    SHADOW_REVERSAL_DAYS,
    MoneyLeft,
    format_day,
    rules_cover,
)
from fraud_recovery.ledger import Ledger, entry_line, for_letters, own_account, own_card
from fraud_recovery.outbox import Draft, DraftKind, OutboxStatus, Proposal, propose
from fraud_recovery.planner import format_inr
from fraud_recovery.regime import Regime, crosses_rule_change, regime_for
from fraud_recovery.rules import load_rule_book


class CantDraft(ValueError):
    """A letter can't be written now; the message says why, in words the model can pass on."""


def bank_complaint_of(case: Case) -> tuple[str, str]:
    """The bank complaint for the case as it is now: its facts and its confirmed payments. Every
    caller with a case uses this, so a saved draft and a fresh one are written the same way."""
    return bank_complaint(case.letter_facts, for_letters(case))


def exact_values(case: Case, found: Ledger | None) -> frozenset[str]:
    """The values code writes word for word into a letter or the evidence pack, which the output
    gate lets through whole (safety.check_account): the references and receivers of the confirmed
    payments listed (a reference starting 91 then 6 to 9 has a phone number's shape; so has a UPI
    ID made of a mobile number), and the bank's complaint number (a ticket number can have that
    shape too). The model's own words get no such exception."""
    values = set(found.values()) if found else set()
    if number := case.letter_facts.get("bank_complaint_number"):
        values.add(number)
    return frozenset(values)


def bank_complaint(known: Mapping[str, Any], found: Ledger | None = None) -> tuple[str, str]:
    """The subject and body of the written complaint to the victim's bank. `found`: the
    confirmed payments to list (ledger.for_letters), or None to leave [blanks]."""
    reported = reported_text(known)
    intro, requests = _opening(known)
    paragraphs = [
        "To: [your bank's name]",
        "Dear Sir or Madam,",
        intro,
        "\n".join(transaction_lines(known, found=found)),
        *([reported] if reported else []),
        "Please:\n" + numbered(requests),
        SIGNATURE,
    ]
    return f"Complaint: {fraud_summary(known)}", "\n\n".join(paragraphs)


SIGNATURE = "Yours faithfully,\n[your name]\n[your registered mobile number]"


def numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {text}" for i, text in enumerate(items, start=1))


def fraud_summary(known: Mapping[str, Any]) -> str:
    """The fraud in a few words, for a subject line: "fraudulent transaction of ₹40,000 on
    3 Jan 2027", or without the amount and date while they aren't known."""
    when: date | None = known.get("transaction_date")
    amount: Decimal | None = known.get("gross_loss_inr")
    if _several(known):
        if when and amount:
            return f"fraudulent transactions totalling {format_inr(amount)}, {_days(known)}"
        return "fraudulent transactions on my account"
    if when and amount:
        return f"fraudulent transaction of {format_inr(amount)} on {format_day(when)}"
    return "fraudulent transaction on my account"


def the_fraud(known: Mapping[str, Any]) -> str:
    """The same, to use in a sentence: "a fraudulent transaction of ...", "fraudulent
    transactions totalling ..."."""
    return f"{'' if _several(known) else 'a '}{fraud_summary(known)}"


def _days(known: Mapping[str, Any]) -> str:
    """The days of a fraud over several days: "3 Jan 2027 to 5 Jan 2027"."""
    when: date | None = known.get("transaction_date")
    first = format_day(when) if when else "[date of the first fraudulent transaction]"
    return f"{first} to {format_day(known['last_transaction_date'])}"


def account_text(known: Mapping[str, Any], found: Ledger | None = None) -> str:
    """The account or card the money left from: a [blank], with the last digits the victim's
    confirmed messages show, so they fill in the right account."""
    if known.get("credit_card"):
        card = own_card(found) if found else None
        return f"ending {card}" if card else "[last 4 digits of your card]"
    ending = own_account(found) if found else None
    return f"[your account number, ending {ending}]" if ending else "[your account number]"


def transaction_lines(
    known: Mapping[str, Any], account: bool = True, found: Ledger | None = None
) -> list[str]:
    """The account and the transactions, one per line, with [blanks] for what isn't known.
    `account`: start with the account (or card) line. `found`: the confirmed payments to list
    one by one (ledger.for_letters: they fit the facts), or None for a [blank] reference."""
    when: date | None = known.get("transaction_date")
    amount: Decimal | None = known.get("gross_loss_inr")
    lost = format_inr(amount) if amount else "[amount lost]"
    several = _several(known)
    if several:
        dates = f"Dates of the fraudulent transactions: {_days(known)}"
        lost_line = f"Total amount lost: {lost}"
    else:
        day = format_day(when) if when else "[date of the fraudulent transaction]"
        dates = f"Date of the fraudulent transaction: {day}"
        lost_line = f"Amount lost: {lost}"

    if known.get("credit_card"):
        account_line = f"Card: {account_text(known, found)}"
        source = "card statement or app"
        label, blank = "Transaction reference", "reference"
    else:
        account_line = f"Account number: {account_text(known, found)}"
        source = "bank statement or app"
        label, blank = "Transaction reference (UTR)", "UTR"
    if several:
        label = label.replace("reference", "references").replace("(UTR)", "(UTRs)")
        reference = f"{label}: [{blank} of each transaction, from your {source}]"
    else:
        reference = f"{label}: [{blank}, from your {source}]"
    details = [account_line, dates, lost_line] if account else [dates, lost_line]
    recovered: Decimal | None = known.get("recovered_inr")
    if recovered:
        details.append(f"Amount already returned to me: {format_inr(recovered)}")
    if found is None or not found.taken:
        details.append(reference)
    else:
        details.append(
            f"The fraudulent transaction{'s' if len(found.taken) > 1 else ''}, from my bank's "
            "messages:"
        )
        details += [f"{i}. {entry_line(e)}" for i, e in enumerate(found.taken, start=1)]
        if amount is not None and found.total_taken < amount:
            details.append(
                f"Other fraudulent transactions: [date, amount and {blank} of each, from your "
                f"{source}]"
            )
    if found is not None and found.back:
        details.append("Money returned to me, from my bank's messages:")
        details += [f"{i}. {entry_line(e)}" for i, e in enumerate(found.back, start=1)]
    return details


def reported_text(known: Mapping[str, Any]) -> str | None:
    """When and where the fraud was reported, in the victim's voice; None if nowhere yet."""
    reported = []
    if reported_on := known.get("reported_to_bank_on"):
        line = f"I first reported this fraud to the bank on {format_day(reported_on)}"
        if number := known.get("bank_complaint_number"):
            line += f" (complaint number {number})"
        reported.append(line + ".")
    if ncrp_on := known.get("reported_to_ncrp_on"):
        reported.append(
            "I also reported it to the national cybercrime helpline (1930 or cybercrime.gov.in) "
            f"on {format_day(ncrp_on)}."
        )
    return " ".join(reported) or None


def save_bank_complaint(case: Case) -> tuple[Proposal, list[str]]:
    """Put the letter for this case in the outbox, unless the same text is waiting there already.

    Returns the draft and the ids of the ones it replaced.
    """
    subject, body = bank_complaint_of(case)
    for draft in case.outbox:
        waiting = draft.kind is DraftKind.BANK_COMPLAINT and draft.status is OutboxStatus.PROPOSED
        if waiting and (draft.subject, draft.body) == (subject, body):
            return draft, []
    return propose(case.outbox, Draft(kind=DraftKind.BANK_COMPLAINT, subject=subject, body=body))


def how_sentence(known: Mapping[str, Any]) -> str | None:
    """What the letter says about how the money left, if it says anything."""
    how: MoneyLeft | None = known.get("how_money_left")
    return None if how is None else _HOW[how][_several(known)]


def bank_complaint_requests(known: Mapping[str, Any]) -> list[str]:
    """What the letter asks the bank for: the tool shows these to the model, so it can tell the
    victim without guessing (it can't see the letter itself)."""
    return _opening(known)[1]


def _several(known: Mapping[str, Any]) -> bool:
    """True for a fraud over several days (a last transaction date after the first)."""
    last: date | None = known.get("last_transaction_date")
    first: date | None = known.get("transaction_date")
    return last is not None and (first is None or last > first)


def _opening(known: Mapping[str, Any]) -> tuple[str, list[str]]:
    """The opening paragraph and the numbered requests, for the rules that apply to this case."""
    when: date | None = known.get("transaction_date")
    regime = regime_for(when) if when else None
    how: MoneyLeft | None = known.get("how_money_left")
    covered = rules_cover(how, None if regime is None else regime is Regime.RBI_2017)
    several = _several(known)
    intro, requests = _rules_part(
        regime,
        cross_border=bool(known.get("cross_border")),
        credit_card=bool(known.get("credit_card")),
        covered=covered is not False,
        several=several,
    )
    # A fraud that began before 1 Jan 2027 and went on after it: the later payments fall under
    # the 2026 rules (para 3(2)), which also cover a payment made under threat.
    if (
        when is not None
        and crosses_rule_change(when, known.get("last_transaction_date"))
        and rules_cover(how, older=False) is not False
    ):
        requests.insert(2, newer_rules_request())
    if sentence := how_sentence(known):
        intro += f" {sentence}"
    return intro, requests


# What the victim said about how the money left, in their words for the letter, for one
# transaction and for several. Each sentence says exactly what the answer means, and nothing
# more (no "I never shared an OTP").
_HOW = {
    MoneyLeft.TAKEN_WITHOUT_VICTIM: (
        "I did not make or authorise this transaction.",
        "I did not make or authorise these transactions.",
    ),
    MoneyLeft.CREDENTIALS_TRICKED: (
        "It was made by someone else, using details obtained from me by fraud.",
        "They were made by someone else, using details obtained from me by fraud.",
    ),
    MoneyLeft.PAID_UNDER_THREAT: (
        "I made this payment myself, under threat from a third party.",
        "I made these payments myself, under threat from a third party.",
    ),
    MoneyLeft.PAID_AFTER_DECEPTION: (
        "I made this payment myself after being deceived by a fraudster.",
        "I made these payments myself after being deceived by a fraudster.",
    ),
}


def newer_rules_request(ask: str = "Examine") -> str:
    """For a fraud that crosses 1 Jan 2027: the later payments fall under the 2026 rules."""
    book = load_rule_book()
    card = book.card("rbi2026.applicability")
    return (
        f"{ask} the transactions made on or after 1 Jan 2027 under the "
        f"{book.sources[card.source].title}, which apply to them (para {card.paragraph})."
    )


def _rules_part(
    regime: Regime | None,
    *,
    cross_border: bool,
    credit_card: bool,
    covered: bool,
    several: bool = False,
) -> tuple[str, list[str]]:
    """The opening sentence and the numbered requests, each citing the rule it relies on.

    Every version asks first to stop further fraudulent transactions: it limits the loss, and
    both sets of rules require it (2017 circular, para 5; 2026 Directions, para 76J).
    """
    transactions = "transactions" if several else "transaction"
    a_fraudulent = "" if several else "a "
    if not covered:  # a payment the victim made: ask for help, claim no right to a refund
        return (
            "I am writing to report a fraud on my account.",
            [
                "Stop any further fraudulent transactions on my account at once.",
                "Acknowledge this complaint with a complaint number and the date and time you "
                "received it.",
                "Tell me in writing what you can do to help recover the money, and your decision.",
            ],
        )
    if regime is None:  # no date yet: we don't know which rules apply, so cite none
        return (
            f"I am writing to report {a_fraudulent}fraudulent electronic banking {transactions} "
            "on my account.",
            [
                "Stop any further fraudulent transactions on my account at once.",
                "Acknowledge this complaint with a complaint number and the date and time you "
                "received it.",
                f"Examine {'these' if several else 'this'} {transactions} under the RBI rules on "
                "customer liability in fraudulent electronic banking transactions, and reverse "
                "the amount to my account as they provide.",
                "Reply to me in writing with your decision. If you hold me liable for any part of "
                "the loss, give me the reasons and the supporting details.",
            ],
        )
    book = load_rule_book()

    def para(card_id: str) -> str:
        return book.card(card_id).paragraph

    def title(card_id: str) -> str:
        return book.sources[book.card(card_id).source].title

    if regime is Regime.RBI_2017:
        circular = "rbi2017.reversal"
        return (
            f"I am writing under the {title(circular)} to report {a_fraudulent}fraudulent "
            f"electronic banking {transactions} on my account.",
            [
                "Stop any further fraudulent transactions on my account at once "
                f"(para {para('rbi2017.reporting_and_alerts')}).",
                "Acknowledge this complaint with a complaint number and the date and time you "
                f"received it (para {para('rbi2017.reporting_and_alerts')}).",
                "Credit the amount to my account (shadow reversal) within 10 working days of being "
                f"notified (para {para(circular)}).",
                "Resolve my complaint within the time your policy sets, and no later than "
                f"{RESOLUTION_DAYS_OLDER_RULES} days from receiving it "
                f"(para {para('rbi2017.resolution_time')}).",
                "If you hold me liable for any part of the loss, give me the reasons and the "
                "supporting details: the burden of proving customer liability lies on the bank "
                f"(para {para('rbi2017.burden_of_proof')}).",
            ],
        )
    days = RESOLUTION_DAYS_CROSS_BORDER if cross_border else RESOLUTION_DAYS_DOMESTIC
    # 76R: for a credit card, a provisional credit within 5 calendar days of the report.
    shadow = (
        [
            "Give me a shadow (provisional) reversal of the amount on my card within "
            f"{SHADOW_REVERSAL_DAYS} calendar days of receiving this complaint "
            f"(para {para('rbi2026.reversal')})."
        ]
        if credit_card
        else []
    )
    return (
        f"I am writing under the {title('rbi2026.resolution_time')} to report {a_fraudulent}"
        f"fraudulent electronic banking {transactions} on my account.",
        [
            "Stop any further fraudulent transactions on my account at once "
            f"(para {para('rbi2026.bank_first_response')}).",
            "Acknowledge this complaint with a complaint number and the date and time you "
            f"received it (para {para('rbi2026.acknowledgement')}).",
            *shadow,
            "Examine my liability and reverse the amount to my account as the Directions provide "
            f"(paras {para('rbi2026.zero_liability_bank_negligence')} to "
            f"{para('rbi2026.customer_negligence_liability').split(', ')[-1]}).",
            "Resolve my complaint within the time your policy sets, and no later than "
            f"{days} calendar days from receiving it (para {para('rbi2026.resolution_time')}).",
            "If you reject my claim in full or in part, give me the reasons and the supporting "
            f"details (para {para('rbi2026.rejection_reasons')}).",
        ],
    )
