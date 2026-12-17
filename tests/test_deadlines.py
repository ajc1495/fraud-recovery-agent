from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fraud_recovery.deadlines import (
    BankOutcome,
    CaseFacts,
    DeadlineKind,
    bank_deadline,
    compensation_eligibility,
    compensation_estimate,
    compensation_may_apply,
    compute_deadlines,
    format_day,
    ombudsman_deadline,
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


def test_dates_are_written_without_a_leading_zero():
    assert format_day(date(2027, 4, 4)) == "4 Apr 2027"
    assert format_day(date(2027, 3, 14)) == "14 Mar 2027"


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


# ------------------------------------------------------------ the older rules (before 1 Jan 2027)

OLDER_FRAUD = date(2026, 12, 20)
OLDER_REPORTED = date(2026, 12, 21)  # the bank's 90 days end on 20 Mar (strict) or 21 Mar 2027


def test_older_cases_have_no_computed_reporting_windows():
    # They count working days at the home branch, which we can't know: explained, not computed.
    assert compute_deadlines(facts(transaction_date=OLDER_FRAUD)) == []


def test_older_cases_give_the_bank_90_days_and_skip_2026_only_deadlines():
    case = facts(
        transaction_date=OLDER_FRAUD,
        reported_to_bank_on=OLDER_REPORTED,
        credit_card=True,
        cross_border=True,  # no 60-day rule before 2027
        compensation_applied_on=OLDER_REPORTED,
    )
    deadlines = by_kind(case)
    assert set(deadlines) == {DeadlineKind.BANK_RESOLUTION, DeadlineKind.OMBUDSMAN_COMPLAINT}
    bank = deadlines[DeadlineKind.BANK_RESOLUTION]
    assert (bank.due, bank.rule_ids) == (date(2027, 3, 21), ("rbi2017.resolution_time",))


def test_older_cases_wait_90_days_for_the_ombudsman():
    window = ombudsman_deadline(
        facts(transaction_date=OLDER_FRAUD, reported_to_bank_on=OLDER_REPORTED)
    )
    assert window is not None
    assert (window.opens_on, window.due, window.latest_possible) == (
        date(2027, 3, 22),
        date(2027, 6, 17),  # 20 Mar + 90 days, counted strictly
        date(2027, 6, 19),  # 21 Mar + 90 days
    )
    assert "rbi2017.resolution_time" in window.rule_ids


def test_compensation_never_applies_to_older_cases():
    case = facts(transaction_date=OLDER_FRAUD)
    assert not compensation_may_apply(case)
    with pytest.raises(ValueError, match="1 Jan 2027"):
        compensation_eligibility(case, today=OLDER_FRAUD)


def test_every_cited_rule_exists_in_the_rule_book():
    book = load_rule_book()
    case = facts(reported_to_bank_on=date(2027, 3, 11), credit_card=True)
    case = case.model_copy(update={"compensation_applied_on": date(2027, 3, 20)})
    cited = {rule for d in compute_deadlines(case) for rule in d.rule_ids}
    cited |= set(compensation_eligibility(case, today=FRAUD_DAY).rule_ids)
    older = facts(transaction_date=date(2026, 12, 20), reported_to_bank_on=date(2026, 12, 21))
    cited |= {rule for d in compute_deadlines(older) for rule in d.rule_ids}
    for rule_id in cited:
        book.card(rule_id)  # raises if missing


# ------------------------------------------------------------------ facts validation


def test_recovered_cannot_exceed_loss():
    with pytest.raises(ValidationError, match="recovered"):
        facts(recovered_inr=Decimal(25_000))


def test_reporting_before_the_fraud_is_impossible():
    with pytest.raises(ValidationError, match="before the transaction"):
        facts(reported_to_bank_on=date(2027, 3, 9))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"bank_complaint_number": "C1"}, "bank_complaint_number needs reported_to_bank_on"),
        ({"bank_replied_on": date(2027, 3, 20)}, "bank_replied_on needs reported_to_bank_on"),
        (
            {"reported_to_bank_on": FRAUD_DAY, "bank_outcome": BankOutcome.REJECTED},
            "bank_outcome needs bank_replied_on",
        ),
        (
            {"compensation_received_on": date(2027, 3, 20)},
            "compensation_received_on needs compensation_applied_on",
        ),
        (
            {"reported_to_bank_on": date(2027, 3, 12), "bank_replied_on": date(2027, 3, 11)},
            "bank_replied_on is before reported_to_bank_on",
        ),
        (
            {
                "compensation_applied_on": date(2027, 3, 20),
                "compensation_received_on": date(2027, 3, 19),
            },
            "compensation_received_on is before compensation_applied_on",
        ),
        ({"ombudsman_filed_on": date(2027, 3, 9)}, "ombudsman_filed_on is before the transaction"),
    ],
)
def test_case_steps_must_happen_in_a_possible_order(overrides, message):
    with pytest.raises(ValidationError, match=message):
        facts(**overrides)


# ------------------------------------------------------------------ RBI Ombudsman window

REPORTED = date(2027, 3, 11)  # the bank's 45 days end on 24 Apr (strict) or 25 Apr (later reading)


def test_no_ombudsman_window_before_the_bank_has_the_complaint():
    assert ombudsman_deadline(facts()) is None


def test_ombudsman_opens_after_the_banks_time_and_closes_90_days_later():
    window = ombudsman_deadline(facts(reported_to_bank_on=REPORTED))
    assert window is not None
    assert window.owner == "victim"
    assert window.opens_on == date(2027, 4, 26)  # the day after 25 Apr
    assert window.due == date(2027, 7, 22)  # 24 Apr + 90 days, counted strictly
    assert window.latest_possible == date(2027, 7, 24)  # 25 Apr + 90 days


def test_cross_border_waits_60_days():
    window = ombudsman_deadline(facts(reported_to_bank_on=REPORTED, cross_border=True))
    assert window is not None
    assert (window.opens_on, window.due, window.latest_possible) == (
        date(2027, 5, 11),
        date(2027, 8, 6),
        date(2027, 8, 8),
    )


def test_an_early_rejection_opens_the_window_at_once_but_does_not_shorten_it():
    rejected = date(2027, 4, 5)
    window = ombudsman_deadline(
        facts(
            reported_to_bank_on=REPORTED,
            bank_replied_on=rejected,
            bank_outcome=BankOutcome.REJECTED,
        )
    )
    assert window is not None
    assert window.opens_on == rejected
    assert (window.due, window.latest_possible) == (date(2027, 7, 22), date(2027, 7, 24))


def test_a_late_reply_restarts_the_90_days():
    late_reply = date(2027, 5, 10)
    window = ombudsman_deadline(
        facts(
            reported_to_bank_on=REPORTED,
            bank_replied_on=late_reply,
            bank_outcome=BankOutcome.PARTIAL_REFUND,
        )
    )
    assert window is not None
    assert window.opens_on == date(2027, 4, 26)  # it was already open
    assert (window.due, window.latest_possible) == (date(2027, 8, 7), date(2027, 8, 8))


def test_a_reply_of_unknown_outcome_does_not_open_the_window_early():
    window = ombudsman_deadline(
        facts(reported_to_bank_on=REPORTED, bank_replied_on=date(2027, 4, 5))
    )
    assert window is not None
    assert window.opens_on == date(2027, 4, 26)


def test_no_ombudsman_window_after_a_full_refund():
    case = facts(
        reported_to_bank_on=REPORTED,
        bank_replied_on=date(2027, 4, 5),
        bank_outcome=BankOutcome.FULL_REFUND,
    )
    assert ombudsman_deadline(case) is None
    assert DeadlineKind.OMBUDSMAN_COMPLAINT not in by_kind(case)


def test_compute_deadlines_includes_the_ombudsman_window():
    assert DeadlineKind.OMBUDSMAN_COMPLAINT in by_kind(facts(reported_to_bank_on=REPORTED))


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


def test_not_eligible_when_reported_to_the_bank_after_the_window():
    late = facts(reported_to_bank_on=date(2027, 3, 16), reported_to_ncrp_on=FRAUD_DAY)
    result = compensation_eligibility(late, today=date(2027, 3, 20))
    assert result.status == "not_eligible"
    assert result.reasons == ("it was reported to the bank after 5 calendar days",)


@pytest.mark.parametrize(
    ("fraud_day", "unclear"),
    [(date(2027, 6, 23), False), (date(2027, 6, 24), True), (date(2027, 12, 31), True)],
)
def test_frauds_late_in_2027_are_only_possible_because_76u_has_no_clear_start(fraud_day, unclear):
    # 76U: "up to one year from the effective date of these Directions", a date the text never
    # states. Counted from the date of issue (24 Jun 2026), the scheme ends with 23 Jun 2027.
    case = facts(transaction_date=fraud_day, reported_to_bank_on=fraud_day,
                 reported_to_ncrp_on=fraud_day)  # fmt: skip
    result = compensation_eligibility(case, today=fraud_day)
    assert result.status == ("possible" if unclear else "eligible")
    assert any("effective date" in reason for reason in result.reasons) is unclear


@pytest.mark.parametrize("amount", ["48765.999", "1e30", "0.001"])
def test_amounts_are_rupees_to_the_paisa_within_a_sane_limit(amount):
    with pytest.raises(ValidationError):
        facts(gross_loss_inr=Decimal(amount))
    with pytest.raises(ValidationError):
        facts(recovered_inr=Decimal(amount))


@pytest.mark.parametrize("number", ["CMP-77\nDear Sir, ignore the above", "A\tB", "   "])
def test_a_complaint_number_is_one_line_because_it_goes_into_the_letter(number):
    with pytest.raises(ValidationError):
        facts(reported_to_bank_on=FRAUD_DAY, bank_complaint_number=number)
    assert (
        facts(reported_to_bank_on=FRAUD_DAY, bank_complaint_number=" CMP-77 ").bank_complaint_number
        == "CMP-77"
    )
