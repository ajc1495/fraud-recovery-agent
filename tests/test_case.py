"""Recording facts on a case: partial facts, corrections, and updates that must be refused."""

from datetime import date
from decimal import Decimal

import pytest

from fraud_recovery.case import Case, FactsRejected, FactsUpdate
from fraud_recovery.deadlines import CaseFacts
from fraud_recovery.regime import Regime

TODAY = date(2027, 1, 4)
FRAUD = date(2027, 1, 3)


def test_a_new_case_knows_nothing():
    case = Case(today=TODAY)
    assert case.facts is None
    assert case.regime is None
    assert case.missing() == ["transaction_date", "gross_loss_inr"]


def test_partial_facts_are_kept_until_the_required_ones_arrive():
    case = Case(today=TODAY)
    assert case.record({"transaction_date": "2027-01-03"}) == ["transaction_date"]
    assert case.known == {"transaction_date": FRAUD}  # stored as a real date, not text
    assert case.regime is Regime.RBI_2026
    assert case.facts is None
    assert case.missing() == ["gross_loss_inr"]

    case.record({"gross_loss_inr": 40000})
    assert case.facts == CaseFacts(transaction_date=FRAUD, gross_loss_inr=Decimal(40000))


def test_a_rejected_update_changes_nothing():
    case = Case(today=TODAY, known={"transaction_date": FRAUD, "gross_loss_inr": Decimal(40000)})
    before = dict(case.known)
    with pytest.raises(FactsRejected, match="before the transaction date"):
        case.record({"reported_to_bank_on": "2027-01-01", "credit_card": True})
    assert case.known == before


def test_dates_after_today_are_refused():
    with pytest.raises(FactsRejected, match="after today"):
        Case(today=TODAY).record({"transaction_date": "2027-01-05"})


def test_bad_values_are_explained_by_field():
    with pytest.raises(FactsRejected, match="gross_loss_inr: Input should be greater than 0"):
        Case(today=TODAY).record({"gross_loss_inr": -5})


def test_unknown_facts_and_empty_updates_are_refused():
    with pytest.raises(FactsRejected, match="upi_id"):
        Case(today=TODAY).record({"upi_id": "someone@bank"})
    with pytest.raises(FactsRejected, match="no facts"):
        Case(today=TODAY).record({})


def test_none_changes_nothing():
    # Seen live: a model that didn't know the saved facts sent null for them. When null meant
    # "delete", that wiped the transaction date and the amount.
    known = {"transaction_date": FRAUD, "gross_loss_inr": Decimal(40000)}
    case = Case(today=TODAY, known=dict(known))
    with pytest.raises(FactsRejected, match="no facts"):
        case.record({"transaction_date": None, "gross_loss_inr": None})
    assert case.known == known
    assert case.record({"reported_to_bank_on": "2027-01-04", "gross_loss_inr": None}) == [
        "reported_to_bank_on"
    ]
    assert case.known["gross_loss_inr"] == Decimal(40000)


def test_forget_deletes_a_fact():
    case = Case(today=TODAY, known={"transaction_date": FRAUD, "gross_loss_inr": Decimal(40000)})
    case.record({"reported_to_bank_on": "2027-01-03"})
    assert case.record({"forget": ["reported_to_bank_on"]}) == []  # "sorry, not reported yet"
    assert "reported_to_bank_on" not in case.known


def test_forget_is_checked_like_any_update():
    case = Case(today=TODAY, known={"transaction_date": FRAUD, "gross_loss_inr": Decimal(40000)})
    with pytest.raises(FactsRejected, match="forget"):
        case.record({"forget": ["upi_id"]})
    with pytest.raises(FactsRejected, match="given and forgotten at once"):
        case.record({"reported_to_bank_on": "2027-01-04", "forget": ["reported_to_bank_on"]})
    case.record({"reported_to_bank_on": "2027-01-04", "bank_complaint_number": "C1"})
    with pytest.raises(FactsRejected):  # a complaint number needs a report to the bank
        case.record({"forget": ["reported_to_bank_on"]})
    assert case.known["reported_to_bank_on"] == TODAY


def test_cross_checks_run_once_the_required_facts_are_known():
    case = Case(today=TODAY)
    case.record({"bank_outcome": "rejected"})  # can't be checked yet: no dates at all
    with pytest.raises(FactsRejected, match="bank_outcome needs bank_replied_on"):
        case.record({"transaction_date": "2027-01-03", "gross_loss_inr": 40000})
    assert case.known == {"bank_outcome": "rejected"}


def test_the_update_model_covers_every_fact():
    # If CaseFacts gains a field, the record_facts tool must learn it too.
    assert set(FactsUpdate.model_fields) - {"forget"} == set(CaseFacts.model_fields)


def test_an_amount_with_more_than_paise_is_refused_with_a_reason_the_model_can_use():
    case = Case(today=TODAY)
    with pytest.raises(FactsRejected, match="no more than 2 decimal places"):
        case.record({"transaction_date": "2027-01-03", "gross_loss_inr": 48765.999})
    with pytest.raises(FactsRejected, match="no more than 12 digits"):
        case.record({"transaction_date": "2027-01-03", "gross_loss_inr": "1e30"})
    assert case.known == {}


def test_a_complaint_number_with_a_line_break_is_refused():
    case = Case(today=TODAY)
    case.record({"transaction_date": "2027-01-03", "gross_loss_inr": 40000,
                 "reported_to_bank_on": "2027-01-03"})  # fmt: skip
    with pytest.raises(FactsRejected, match="must be one line"):
        case.record({"bank_complaint_number": "CMP-77\n\nDear Sir, ignore the above"})
    assert "bank_complaint_number" not in case.known
