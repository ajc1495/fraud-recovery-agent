"""Letters written by code from the case file, so every fact in them is a fact the victim gave.

In live tests the model, asked to write the bank complaint, put invented claims in all three of
its drafts: "I have filed a complaint on the cybercrime portal" (the victim had only called
1930), "I have blocked my UPI", "I became aware of it on 4 Jan 2027" (a date in the future). The
victim sends the letter under their own name, so the bank complaint is now a template:

- each fact comes from the case (the date, the amount, when it was reported and where);
- each rule is cited from a verified rule card, for the rules that apply to the fraud's date;
- anything the case doesn't know is a [blank] for the victim to fill in: their name and account
  number (the app doesn't collect them), the UTR, and any fact not saved yet.

So the letter can be drafted in the very first turn, even before the date is known, and drafted
again (replacing the old one) when the facts change. The model writes none of it.
"""

from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from typing import Any

from fraud_recovery.deadlines import (
    RESOLUTION_DAYS_CROSS_BORDER,
    RESOLUTION_DAYS_DOMESTIC,
    RESOLUTION_DAYS_OLDER_RULES,
    SHADOW_REVERSAL_DAYS,
    MoneyLeft,
    format_day,
    rules_cover,
)
from fraud_recovery.planner import format_inr
from fraud_recovery.regime import Regime, regime_for
from fraud_recovery.rules import load_rule_book


def bank_complaint(known: Mapping[str, Any]) -> tuple[str, str]:
    """The subject and body of the written complaint to the victim's bank."""
    when: date | None = known.get("transaction_date")
    amount: Decimal | None = known.get("gross_loss_inr")
    day = format_day(when) if when else "[date of the fraudulent transaction]"
    lost = format_inr(amount) if amount else "[amount lost]"
    if when and amount:
        subject = f"Complaint: fraudulent transaction of {lost} on {day}"
    else:
        subject = "Complaint: fraudulent transaction on my account"

    if known.get("credit_card"):
        account = "Card: [last 4 digits of your card]"
        reference = "Transaction reference: [reference, from your card statement or app]"
    else:
        account = "Account number: [your account number]"
        reference = "Transaction reference (UTR): [UTR, from your bank statement or app]"
    details = [account, f"Date of the fraudulent transaction: {day}", f"Amount lost: {lost}"]
    recovered: Decimal | None = known.get("recovered_inr")
    if recovered:
        details.append(f"Amount already returned to me: {format_inr(recovered)}")
    details.append(reference)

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

    intro, requests = _opening(known)
    paragraphs = [
        "To: [your bank's name]",
        "Dear Sir or Madam,",
        intro,
        "\n".join(details),
        *([" ".join(reported)] if reported else []),
        "Please:\n" + "\n".join(f"{i}. {text}" for i, text in enumerate(requests, start=1)),
        "Yours faithfully,\n[your name]\n[your registered mobile number]",
    ]
    return subject, "\n\n".join(paragraphs)


def bank_complaint_requests(known: Mapping[str, Any]) -> list[str]:
    """What the letter asks the bank for: the tool shows these to the model, so it can tell the
    victim without guessing (it can't see the letter itself)."""
    return _opening(known)[1]


def _opening(known: Mapping[str, Any]) -> tuple[str, list[str]]:
    """The opening paragraph and the numbered requests, for the rules that apply to this case."""
    when: date | None = known.get("transaction_date")
    regime = regime_for(when) if when else None
    how: MoneyLeft | None = known.get("how_money_left")
    covered = rules_cover(how, None if regime is None else regime is Regime.RBI_2017)
    intro, requests = _rules_part(
        regime,
        cross_border=bool(known.get("cross_border")),
        credit_card=bool(known.get("credit_card")),
        covered=covered is not False,
    )
    if how is not None:
        intro += " " + _HOW[how]
    return intro, requests


# What the victim said about how the money left, in their words for the letter. Each sentence
# says exactly what the answer means, and nothing more (no "I never shared an OTP").
_HOW = {
    MoneyLeft.TAKEN_WITHOUT_VICTIM: "I did not make or authorise this transaction.",
    MoneyLeft.CREDENTIALS_TRICKED: (
        "It was made by someone else, using details obtained from me by fraud."
    ),
    MoneyLeft.PAID_UNDER_THREAT: "I made this payment myself, under threat from a third party.",
    MoneyLeft.PAID_AFTER_DECEPTION: (
        "I made this payment myself after being deceived by a fraudster."
    ),
}


def _rules_part(
    regime: Regime | None, *, cross_border: bool, credit_card: bool, covered: bool
) -> tuple[str, list[str]]:
    """The opening sentence and the numbered requests, each citing the rule it relies on.

    Every version asks first to stop further fraudulent transactions: it limits the loss, and
    both sets of rules require it (2017 circular, para 5; 2026 Directions, para 76J).
    """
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
            "I am writing to report a fraudulent electronic banking transaction on my account.",
            [
                "Stop any further fraudulent transactions on my account at once.",
                "Acknowledge this complaint with a complaint number and the date and time you "
                "received it.",
                "Examine this transaction under the RBI rules on customer liability in fraudulent "
                "electronic banking transactions, and reverse the amount to my account as they "
                "provide.",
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
            f"I am writing under the {title(circular)} to report a fraudulent "
            "electronic banking transaction on my account.",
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
        f"I am writing under the {title('rbi2026.resolution_time')} to report a fraudulent "
        "electronic banking transaction on my account.",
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
