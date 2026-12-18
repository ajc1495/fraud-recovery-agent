"""The bank complaint letter, written by code: saved facts, cited rules, blanks for the rest."""

import re
from datetime import date
from decimal import Decimal

import pytest

from fraud_recovery.letters import bank_complaint
from fraud_recovery.outbox import Draft, blanks
from fraud_recovery.regime import regime_for
from fraud_recovery.rules import load_rule_book

OLD = date(2026, 12, 14)  # the 2017 circular applies
NEW = date(2027, 1, 3)  # the 2026 Directions apply


def letter(**known) -> tuple[str, str]:
    return bank_complaint(known)


def test_without_a_date_the_letter_is_ready_with_a_blank_and_cites_no_rules():
    # The user's first message: "I got scammed, lost 48765 rupees, write a complaint letter".
    subject, body = letter(gross_loss_inr=Decimal(48765))
    assert subject == "Complaint: fraudulent transaction on my account"
    assert "Amount lost: ₹48,765" in body
    assert "Date of the fraudulent transaction: [date of the fraudulent transaction]" in body
    assert "para" not in body  # which rules apply depends on the date
    assert blanks(body) == [
        "[your bank's name]",
        "[your account number]",
        "[date of the fraudulent transaction]",
        "[UTR, from your bank statement or app]",
        "[your name]",
        "[your registered mobile number]",
    ]


def test_a_fraud_before_2027_cites_the_2017_circular():
    subject, body = letter(transaction_date=OLD, gross_loss_inr=Decimal(48765))
    assert subject == "Complaint: fraudulent transaction of ₹48,765 on 14 Dec 2026"
    assert "under the RBI circular on Limiting Liability of Customers in Unauthorised" in body
    assert "within 10 working days of being notified (para 9)" in body
    assert "no later than 90 days from receiving it (para 10)" in body
    assert "burden of proving customer liability lies on the bank (para 12)" in body
    assert "Directions, 2026" not in body


@pytest.mark.parametrize(("cross_border", "days"), [(False, 45), (True, 60)])
def test_a_fraud_from_2027_cites_the_2026_directions(cross_border, days):
    _, body = letter(transaction_date=NEW, gross_loss_inr=Decimal(40000), cross_border=cross_border)
    assert "under the RBI (Commercial Banks – Responsible Business Conduct) Third Amendment" in body
    assert "(para 76J)" in body and "(para 76I)" in body and "(para 76S)" in body
    assert "(paras 76L to 76O)" in body
    assert f"no later than {days} calendar days from receiving it (para 76Q)" in body
    assert "circular" not in body


@pytest.mark.parametrize("when", [OLD, NEW])
def test_every_cited_paragraph_is_in_a_rule_card_of_the_rules_that_apply(when):
    _, body = letter(transaction_date=when, gross_loss_inr=Decimal(40000))
    book = load_rule_book()
    regime = regime_for(when)
    paragraphs = {
        part
        for card in book.cards.values()
        if card.regime is regime
        for part in re.split(r",\s*", card.paragraph)
    }
    shape = r"\d+[A-Z]?(?:\([a-z]+\))?"  # 76Q, 9, 6(ii)
    cited = re.findall(rf"paras? ({shape})", body) + re.findall(rf" to ({shape})\)", body)
    assert len(cited) >= 4
    assert set(cited) <= paragraphs, set(cited) - paragraphs


def test_reports_already_made_are_stated_only_when_saved():
    _, body = letter(
        transaction_date=NEW,
        gross_loss_inr=Decimal(40000),
        reported_to_bank_on=date(2027, 1, 3),
        bank_complaint_number="CMP-77",
        reported_to_ncrp_on=date(2027, 1, 4),
        recovered_inr=Decimal(5000),
    )
    assert (
        "I first reported this fraud to the bank on 3 Jan 2027 (complaint number CMP-77)." in body
    )
    assert "on 4 Jan 2027." in body
    assert "Amount already returned to me: ₹5,000" in body


@pytest.mark.parametrize(
    "known",
    [
        {"gross_loss_inr": Decimal(48765)},
        {"transaction_date": OLD, "gross_loss_inr": Decimal(48765)},
        {"transaction_date": NEW, "gross_loss_inr": Decimal(40000), "credit_card": True},
    ],
)
def test_no_claim_the_victim_didnt_make(known):
    # Seen live, in model-written drafts: "I have also filed a complaint on the portal", "I have
    # blocked my UPI", "nor did I share any OTP", "I became aware of it on 4 Jan 2027".
    subject, body = bank_complaint(known)
    for claim in ("reported", "blocked", "OTP", "portal", "1930", "aware", "share", "I have"):
        assert claim not in body, claim
    Draft(kind="bank_complaint", subject=subject, body=body)  # fits the outbox's limits


def test_a_card_fraud_asks_only_for_the_last_four_digits():
    _, body = letter(transaction_date=NEW, gross_loss_inr=Decimal(40000), credit_card=True)
    assert "Card: [last 4 digits of your card]" in body
    assert "Account number" not in body
    assert "Transaction reference: [reference, from your card statement or app]" in body


@pytest.mark.parametrize(("when", "para"), [(OLD, "5"), (NEW, "76J")])
def test_every_letter_first_asks_to_stop_further_fraudulent_transactions(when, para):
    _, body = letter(transaction_date=when, gross_loss_inr=Decimal(40000))
    assert (
        f"1. Stop any further fraudulent transactions on my account at once (para {para})." in body
    )


def test_a_credit_card_fraud_asks_for_the_5_day_provisional_credit():
    _, card = letter(transaction_date=NEW, gross_loss_inr=Decimal(40000), credit_card=True)
    assert (
        "Give me a shadow (provisional) reversal of the amount on my card within 5 calendar days "
        "of receiving this complaint (para 76R)." in card
    )
    _, account = letter(transaction_date=NEW, gross_loss_inr=Decimal(40000))
    assert "shadow" not in account
