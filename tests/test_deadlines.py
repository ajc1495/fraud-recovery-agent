from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fraud_recovery.deadlines import (
    CaseFacts,
    DeadlineKind,
    bank_deadline,
    compensation_eligibility,
    compensation_estimate,
    compute_deadlines,
    victim_deadline,
)
from fraud_recovery.rules import load_rule_book

FRAUD_DAY = date(2027, 3, 10)


def facts(**overrides) -> CaseFacts:
    base = {
        "transaction_date": FRAUD_DAY,
        "gross_loss_inr": Decimal(20_000),
        "victim_is_individual": True,
        "compensation_claimed_before": False,
    }
    return CaseFacts(**(base | overrides))


def by_kind(case: CaseFacts):
    return {d.kind: d for d in compute_deadlines(case)}


# ------------------------------------------------------------------ counting "within N days"


def test_victim_deadline_uses_the_stricter_reading_and_keeps_the_looser_one():
    assert victim_deadline(date(2027, 3, 10), 5) == (date(2027, 3, 14), date(2027, 3, 15))


def test_bank_deadline_uses_the_later_reading():
    assert bank_deadline(date(2027, 3, 10), 45) == date(2027, 4, 24)


def test_windows_cross_month_and_year_ends():
    assert victim_deadline(date(2027, 2, 26), 5) == (date(2027, 3, 2), date(2027, 3, 3))
    assert bank_deadline(date(2027, 12, 20), 45) == date(2028, 2, 3)


# ------------------------------------------------------------------ compute_deadlines


def test_fresh_case_has_both_reporting_deadlines():
    deadlines = by_kind(facts())
    assert set(deadlines) == {DeadlineKind.REPORT_TO_BANK, DeadlineKind.REPORT_TO_NCRP}
    bank = deadlines[DeadlineKind.REPORT_TO_BANK]
    assert (bank.owner, bank.due, bank.latest_possible) == (
        "victim",
        date(2027, 3, 14),
        date(2027, 3, 15),
    )


def test_no_ncrp_deadline_when_compensation_cannot_apply():
    deadlines = by_kind(facts(gross_loss_inr=Decimal(80_000)))
    assert DeadlineKind.REPORT_TO_NCRP not in deadlines
    assert "rbi2026.compensation" not in deadlines[DeadlineKind.REPORT_TO_BANK].rule_ids


def test_bank_gets_45_days_after_the_complaint_or_60_if_cross_border():
    reported = date(2027, 3, 11)
    domestic = by_kind(facts(reported_to_bank_on=reported))[DeadlineKind.BANK_RESOLUTION]
    abroad = by_kind(facts(reported_to_bank_on=reported, cross_border=True))[
        DeadlineKind.BANK_RESOLUTION
    ]
    assert (domestic.owner, domestic.due) == ("bank", date(2027, 4, 25))
    assert abroad.due == date(2027, 5, 10)


def test_credit_card_gets_shadow_reversal_deadline():
    deadlines = by_kind(facts(credit_card=True, reported_to_bank_on=date(2027, 3, 11)))
    assert deadlines[DeadlineKind.SHADOW_REVERSAL].due == date(2027, 3, 16)


def test_compensation_must_be_paid_within_5_days_of_applying():
    deadlines = by_kind(facts(compensation_applied_on=date(2027, 3, 20)))
    assert deadlines[DeadlineKind.COMPENSATION_PAYMENT].due == date(2027, 3, 25)


def test_deadlines_come_earliest_first():
    case = facts(reported_to_bank_on=date(2027, 3, 11), credit_card=True)
    dues = [d.due for d in compute_deadlines(case)]
    assert dues == sorted(dues)


def test_old_regime_transactions_are_refused():
    with pytest.raises(ValueError, match="1 Jan 2027"):
        compute_deadlines(facts(transaction_date=date(2026, 12, 31)))


def test_every_cited_rule_exists_in_the_rule_book():
    book = load_rule_book()
    case = facts(reported_to_bank_on=date(2027, 3, 11), credit_card=True)
    case = case.model_copy(update={"compensation_applied_on": date(2027, 3, 20)})
    cited = {rule for d in compute_deadlines(case) for rule in d.rule_ids}
    cited |= set(compensation_eligibility(case, today=FRAUD_DAY).rule_ids)
    for rule_id in cited:
        book.card(rule_id)  # raises if missing


# ------------------------------------------------------------------ facts validation


def test_recovered_cannot_exceed_loss():
    with pytest.raises(ValidationError, match="recovered"):
        facts(recovered_inr=Decimal(25_000))


def test_reporting_before_the_fraud_is_impossible():
    with pytest.raises(ValidationError, match="before the transaction"):
        facts(reported_to_bank_on=date(2027, 3, 9))


# ------------------------------------------------------------------ compensation amount


@pytest.mark.parametrize(
    ("loss", "recovered", "expected"),
    [
        (10_000, 0, Decimal("8500.00")),
        (10_000, 2_000, Decimal("6800.00")),  # 85% of the *net* loss
        (29_411, 0, Decimal("24999.35")),  # just under the cap
        (29_412, 0, Decimal("25000.00")),  # 85% = 25,000.20, capped
        (50_000, 0, Decimal("25000.00")),
    ],
)
def test_compensation_estimate(loss, recovered, expected):
    case = facts(gross_loss_inr=Decimal(loss), recovered_inr=Decimal(recovered))
    assert compensation_estimate(case) == expected


# ------------------------------------------------------------------ compensation eligibility


def test_eligible_when_everything_is_reported_in_time():
    case = facts(reported_to_bank_on=FRAUD_DAY, reported_to_ncrp_on=date(2027, 3, 12))
    result = compensation_eligibility(case, today=date(2027, 3, 20))
    assert result.status == "eligible"
    assert result.estimate_inr == Decimal("17000.00")


def test_possible_while_the_window_is_open_with_the_date_to_act_by():
    result = compensation_eligibility(facts(), today=date(2027, 3, 11))
    assert result.status == "possible"
    assert "report to the bank by 14 Mar 2027" in result.reasons
    assert "report to cybercrime.gov.in or 1930 by 14 Mar 2027" in result.reasons


def test_on_the_last_possible_day_we_say_act_today():
    result = compensation_eligibility(facts(), today=date(2027, 3, 15))
    assert result.status == "possible"
    assert any("today" in reason for reason in result.reasons)


def test_not_eligible_once_the_window_has_passed_unreported():
    result = compensation_eligibility(facts(), today=date(2027, 3, 16))
    assert result.status == "not_eligible"
    assert result.estimate_inr is None


def test_reporting_on_the_looser_last_day_is_flagged_not_promised():
    case = facts(reported_to_bank_on=date(2027, 3, 15), reported_to_ncrp_on=FRAUD_DAY)
    result = compensation_eligibility(case, today=date(2027, 3, 20))
    assert result.status == "possible"
    assert any("last possible day" in reason for reason in result.reasons)


def test_unknown_answers_keep_it_possible():
    case = facts(
        victim_is_individual=None,
        compensation_claimed_before=None,
        reported_to_bank_on=FRAUD_DAY,
        reported_to_ncrp_on=FRAUD_DAY,
    )
    result = compensation_eligibility(case, today=date(2027, 3, 20))
    assert result.status == "possible"
    assert len(result.reasons) == 2


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"gross_loss_inr": Decimal(50_001)}, "more than ₹50,000"),
        ({"victim_is_individual": False}, "only individuals"),
        ({"compensation_claimed_before": True}, "once in a lifetime"),
        ({"transaction_date": date(2028, 1, 1)}, "one year from 1 Jan 2027"),
    ],
)
def test_hard_blockers(overrides, reason):
    # Reported on time, so the only thing that can block is the override itself.
    day = overrides.get("transaction_date", FRAUD_DAY)
    case = facts(reported_to_bank_on=day, reported_to_ncrp_on=day, **overrides)
    result = compensation_eligibility(case, today=day)
    assert result.status == "not_eligible"
    assert any(reason in r for r in result.reasons)
