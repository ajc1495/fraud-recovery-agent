"""Frauds over several days: two dates, the first payment and the last.

"Report by" dates count from the first payment, the safe choice. A window is "missed" only once
the last payment's has closed too: RBI counts the 5 days from each transaction's occurrence, so
between the two, later payments may still count (and a bank may count a claim from the first).
"""

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fraud_recovery.case import Case, FactsRejected
from fraud_recovery.case_file import render_case_file
from fraud_recovery.deadlines import (
    CaseFacts,
    DeadlineKind,
    MoneyLeft,
    ReportingWindow,
    compensation_eligibility,
    compute_deadlines,
    reporting_window,
)
from fraud_recovery.letters import bank_complaint
from fraud_recovery.planner import Action, ActionKind, ActionStatus, plan_actions
from fraud_recovery.rules import load_rule_book

FIRST = date(2027, 3, 1)  # report by 5 Mar (strict) or 6 Mar (looser reading)
LAST = date(2027, 3, 4)  # this payment's window: 8 Mar (strict) or 9 Mar (looser)
IN_FIRST_WINDOW = date(2027, 3, 5)
LATER_ONLY = date(2027, 3, 8)  # past the first payment's 5 days, not the last one's
CLOSED = date(2027, 3, 10)  # past the last payment's 5 days too
OLDER_FIRST = date(2026, 12, 30)  # under the older rules
NEWER_LAST = date(2027, 1, 2)  # under the 2026 rules
K = ActionKind
S = ActionStatus


def facts(**overrides) -> CaseFacts:
    base = {
        "transaction_date": FIRST,
        "last_transaction_date": LAST,
        "gross_loss_inr": Decimal(30_000),
        "victim_is_individual": True,
        "compensation_claimed_before": False,
    }
    return CaseFacts(**(base | overrides))


def action(case: CaseFacts, kind: ActionKind, today: date) -> Action:
    (found,) = [a for a in plan_actions(case, today) if a.kind is kind]
    return found


# ------------------------------------------------------------------ the facts


def test_one_day_unless_a_later_last_date_is_given():
    one_day = facts(last_transaction_date=None)
    assert one_day.final_transaction_date == FIRST
    assert not one_day.over_several_days
    assert not facts(last_transaction_date=FIRST).over_several_days
    assert facts().final_transaction_date == LAST
    assert facts().over_several_days


def test_the_last_payment_cannot_come_before_the_first():
    with pytest.raises(ValidationError, match="last_transaction_date is before the transaction"):
        facts(last_transaction_date=date(2027, 2, 28))


def test_a_report_may_come_before_the_last_payment():
    # Reported on day 1 and still robbed on day 4: that later loss is the bank's (76O).
    case = facts(reported_to_bank_on=date(2027, 3, 2))
    assert "last_transaction_date" not in case.event_dates()


def test_the_case_saves_the_last_date_and_refuses_one_before_the_first():
    case = Case(today=CLOSED)
    case.record({"transaction_date": FIRST, "gross_loss_inr": 30_000})
    assert case.record({"last_transaction_date": LAST}) == ["last_transaction_date"]
    assert case.facts is not None and case.facts.final_transaction_date == LAST
    with pytest.raises(FactsRejected, match="last_transaction_date is before"):
        case.record({"last_transaction_date": date(2027, 2, 20)})
    with pytest.raises(FactsRejected, match="last_transaction_date .* is after today"):
        case.record({"last_transaction_date": date(2027, 3, 11)})
    assert case.known["last_transaction_date"] == LAST  # a refused update changes nothing


def test_the_plan_refuses_a_last_payment_after_today():
    with pytest.raises(ValueError, match="last_transaction_date is in the future"):
        plan_actions(facts(), today=date(2027, 3, 3))


# ------------------------------------------------------------------ the windows


@pytest.mark.parametrize(
    ("day", "window"),
    [
        (date(2027, 3, 6), ReportingWindow.OPEN),  # the first payment's looser last day
        (date(2027, 3, 7), ReportingWindow.LATER_ONLY),
        (date(2027, 3, 9), ReportingWindow.LATER_ONLY),  # the last payment's looser last day
        (date(2027, 3, 10), ReportingWindow.CLOSED),
    ],
)
def test_where_a_report_falls_against_the_payments_windows(day, window):
    assert reporting_window(facts(), day) is window


def test_a_one_day_fraud_has_no_later_only_window():
    assert reporting_window(facts(last_transaction_date=None), LATER_ONLY) is ReportingWindow.CLOSED


def test_report_by_dates_count_from_the_first_payment():
    deadlines = {d.kind: d for d in compute_deadlines(facts())}
    for kind in (DeadlineKind.REPORT_TO_BANK, DeadlineKind.REPORT_TO_NCRP):
        assert deadlines[kind].due == date(2027, 3, 5)
        assert deadlines[kind].latest_possible == date(2027, 3, 6)


# ------------------------------------------------------------------ compensation


def test_not_yet_reported_after_the_first_window_compensation_is_still_possible():
    result = compensation_eligibility(facts(), today=LATER_ONLY)
    assert result.status == "possible"
    assert result.partial
    assert any("only later payments may still count" in r for r in result.reasons)
    assert any("the bank may count from the first" in r for r in result.reasons)


def test_reported_after_the_first_window_compensation_is_still_possible():
    case = facts(reported_to_bank_on=LATER_ONLY, reported_to_ncrp_on=LATER_ONLY)
    result = compensation_eligibility(case, today=CLOSED)
    assert result.status == "possible"
    assert result.partial
    assert any("more than 5 calendar days after the first payment" in r for r in result.reasons)


def test_compensation_is_missed_only_after_the_last_payments_window():
    result = compensation_eligibility(facts(), today=CLOSED)
    assert result.status == "not_eligible"
    assert "it wasn't reported to the bank within 5 calendar days of the last payment" in (
        result.reasons
    )
    late = facts(reported_to_bank_on=CLOSED, reported_to_ncrp_on=CLOSED)
    result = compensation_eligibility(late, today=CLOSED)
    assert "it was reported to the bank after 5 calendar days of the last payment" in (
        result.reasons
    )


def test_reported_within_the_first_window_every_payment_counts():
    case = facts(reported_to_bank_on=IN_FIRST_WINDOW, reported_to_ncrp_on=IN_FIRST_WINDOW)
    result = compensation_eligibility(case, today=CLOSED)
    assert result.status == "eligible"
    assert not result.partial


def test_payments_after_23_jun_2027_may_be_outside_the_scheme():
    case = facts(
        transaction_date=date(2027, 6, 20),
        last_transaction_date=date(2027, 6, 25),
        reported_to_bank_on=date(2027, 6, 21),
        reported_to_ncrp_on=date(2027, 6, 21),
    )
    result = compensation_eligibility(case, today=date(2027, 6, 26))
    assert result.status == "possible"
    assert result.partial
    assert any("covers the payments after 23 Jun 2027" in r for r in result.reasons)


def test_payments_after_2027_are_outside_the_scheme():
    case = facts(
        transaction_date=date(2027, 12, 30),
        last_transaction_date=date(2028, 1, 2),
        reported_to_bank_on=date(2027, 12, 31),
        reported_to_ncrp_on=date(2027, 12, 31),
    )
    result = compensation_eligibility(case, today=date(2028, 1, 3))
    assert result.status == "possible"
    assert result.partial
    assert "payments after 31 Dec 2027 are outside the scheme" in result.reasons


def test_the_plan_gives_the_compensation_amount_as_a_most():
    found = action(facts(), K.CLAIM_COMPENSATION, LATER_ONLY)
    assert "compensation of at most ₹25,000, the maximum" in found.detail
    assert "less if only some payments count" in found.detail
    found = action(facts(), K.CLAIM_COMPENSATION, IN_FIRST_WINDOW)
    assert "at most" not in found.detail


# ------------------------------------------------------------------ the plan's reporting steps


def test_in_the_first_window_the_full_refund_counts_from_the_first_payment():
    case = facts(how_money_left=MoneyLeft.TAKEN_WITHOUT_VICTIM)
    found = action(case, K.REPORT_TO_BANK, IN_FIRST_WINDOW)
    assert found.due == date(2027, 3, 5)
    assert (
        "Reporting within 5 calendar days of the first payment gets you the full amount back"
        in found.detail
    )


def test_after_the_first_window_it_says_report_today_for_the_later_payments():
    case = facts(how_money_left=MoneyLeft.TAKEN_WITHOUT_VICTIM)
    found = action(case, K.REPORT_TO_BANK, LATER_ONLY)
    assert found.status is S.TODO
    assert found.due is None  # no date to wait for: an in-between payment's window may close today
    assert "Report today." in found.detail
    assert "the 5 days count from each payment" in found.detail
    assert "Each payment you report within 5 calendar days of it comes back in full" in found.detail
    assert "if the bank was at fault" in found.detail
    assert "It is also a condition for compensation" in found.detail
    for rule in (
        "rbi2026.zero_liability_third_party",
        "rbi2026.burden_of_proof",
        "rbi2026.zero_liability_bank_negligence",
    ):
        assert rule in found.rule_ids


def test_after_the_first_window_an_unknown_payment_keeps_its_condition():
    found = action(facts(), K.REPORT_TO_BANK, LATER_ONLY)
    assert "If someone else made the payments without you, and you gave no one a code" in (
        found.detail
    )


def test_a_shared_code_after_the_first_window_keeps_the_compensation_note():
    case = facts(how_money_left=MoneyLeft.CREDENTIALS_TRICKED)
    found = action(case, K.REPORT_TO_BANK, LATER_ONLY)
    assert found.detail.count("Report today.") == 1
    assert "apart from what the compensation scheme covers" in found.detail


def test_after_the_last_window_the_window_has_passed():
    case = facts(how_money_left=MoneyLeft.TAKEN_WITHOUT_VICTIM)
    found = action(case, K.REPORT_TO_BANK, CLOSED)
    assert "The 5-day window has passed" in found.detail
    assert "Report today." not in found.detail


def test_reporting_on_1930_after_the_first_window_still_keeps_compensation_open():
    found = action(facts(), K.REPORT_TO_NCRP, LATER_ONLY)
    assert "to keep the compensation option open for later payments" in found.detail
    assert "report here today" in found.detail
    assert "rbi2026.compensation" in found.rule_ids
    assert "compensation" not in action(facts(), K.REPORT_TO_NCRP, CLOSED).detail


# ------------------------------------------------------------------ across 1 Jan 2027


def older(**overrides) -> CaseFacts:
    return facts(
        **({"transaction_date": OLDER_FIRST, "last_transaction_date": NEWER_LAST} | overrides)
    )


def test_a_fraud_into_2027_follows_the_older_rules_and_names_the_newer_ones():
    case = older(how_money_left=MoneyLeft.TAKEN_WITHOUT_VICTIM)
    found = action(case, K.REPORT_TO_BANK, date(2027, 1, 3))
    assert "the older RBI rules apply to the payments before that day" in found.detail
    assert "Payments from 1 Jan 2027 on fall under RBI's 2026 rules instead" in found.detail
    assert "rbi2026.applicability" in found.rule_ids
    one_older_day = older(last_transaction_date=None, how_money_left=MoneyLeft.TAKEN_WITHOUT_VICTIM)
    assert "2026 rules" not in action(one_older_day, K.REPORT_TO_BANK, date(2027, 1, 3)).detail


def test_a_threat_payment_into_2027_is_covered_by_the_newer_rules():
    case = older(how_money_left=MoneyLeft.PAID_UNDER_THREAT)
    found = action(case, K.REPORT_TO_BANK, date(2027, 1, 3))
    assert "which do count a payment made under threat as a fraud" in found.detail
    assert "rbi2026.fraudulent_transaction" in found.rule_ids
    deceived = older(how_money_left=MoneyLeft.PAID_AFTER_DECEPTION)
    assert "2026 rules" not in action(deceived, K.REPORT_TO_BANK, date(2027, 1, 3)).detail


def test_the_ombudsman_date_counts_from_the_shorter_bank_time():
    # Reported 3 Jan 2027. Older rules: the bank has 90 days; the 2027 payments: 45. The window
    # opens after the longer (never too early) and `due` counts from the shorter (never late).
    case = older(
        how_money_left=MoneyLeft.TAKEN_WITHOUT_VICTIM, reported_to_bank_on=date(2027, 1, 3)
    )
    deadline = {d.kind: d for d in compute_deadlines(case)}[DeadlineKind.OMBUDSMAN_COMPLAINT]
    assert deadline.opens_on == date(2027, 4, 4)
    assert deadline.due == date(2027, 5, 16)  # 30 Jun 2027 if counted from the 90 days
    assert deadline.latest_possible == date(2027, 7, 2)
    assert {"rbi2017.resolution_time", "rbi2026.resolution_time"} <= set(deadline.rule_ids)


def test_a_threat_payment_into_2027_waits_for_the_newer_rules_bank_time():
    # Older rules: not covered, so 30 days; the 2027 payments are covered: 45 days.
    case = older(how_money_left=MoneyLeft.PAID_UNDER_THREAT, reported_to_bank_on=date(2027, 1, 3))
    deadline = {d.kind: d for d in compute_deadlines(case)}[DeadlineKind.OMBUDSMAN_COMPLAINT]
    assert deadline.opens_on == date(2027, 2, 18)
    assert deadline.due == date(2027, 5, 1)
    assert deadline.latest_possible == date(2027, 5, 18)
    assert "rbi2026.resolution_time" in deadline.rule_ids
    assert "rbi2017.resolution_time" not in deadline.rule_ids


def test_every_rule_cited_for_a_fraud_into_2027_exists():
    book = load_rule_book()
    for how in MoneyLeft:
        case = older(how_money_left=how, reported_to_bank_on=date(2027, 1, 3))
        for found in plan_actions(case, date(2027, 1, 3)):
            for rule_id in found.rule_ids:
                book.card(rule_id)  # raises if missing


def test_the_case_file_names_both_rule_sets():
    known = {
        "transaction_date": OLDER_FIRST,
        "last_transaction_date": NEWER_LAST,
        "gross_loss_inr": Decimal(30_000),
        "how_money_left": MoneyLeft.PAID_UNDER_THREAT,
    }
    text = render_case_file(Case(today=date(2027, 1, 3), known=known))
    assert (
        "Rules that apply: older RBI rules (2017 circular, frauds before 1 Jan 2027); payments "
        "from 1 Jan 2027 on fall under the RBI 2026 rules instead." in text
    )
    assert "which do count a payment made under threat as a fraud" in text
    assert "- last_transaction_date: 2027-01-02 (2 Jan 2027)" in text


# ------------------------------------------------------------------ the letter


def test_the_letter_names_every_payment_and_the_total():
    subject, body = bank_complaint(
        {
            "transaction_date": FIRST,
            "last_transaction_date": LAST,
            "gross_loss_inr": Decimal(30_000),
            "how_money_left": MoneyLeft.TAKEN_WITHOUT_VICTIM,
        }
    )
    assert (
        subject == "Complaint: fraudulent transactions totalling ₹30,000, 1 Mar 2027 to 4 Mar 2027"
    )
    assert "Dates of the fraudulent transactions: 1 Mar 2027 to 4 Mar 2027" in body
    assert "Total amount lost: ₹30,000" in body
    assert (
        "Transaction references (UTRs): [UTR of each transaction, from your bank statement or app]"
        in body
    )
    assert "to report fraudulent electronic banking transactions on my account." in body
    assert "I did not make or authorise these transactions." in body


def test_a_card_letter_asks_for_each_reference():
    _, body = bank_complaint(
        {"transaction_date": FIRST, "last_transaction_date": LAST, "credit_card": True}
    )
    assert (
        "Transaction references: [reference of each transaction, from your card statement or app]"
        in body
    )


def test_a_last_date_alone_leaves_the_first_as_a_blank():
    subject, body = bank_complaint({"last_transaction_date": LAST})
    assert subject == "Complaint: fraudulent transactions on my account"
    assert (
        "Dates of the fraudulent transactions: [date of the first fraudulent transaction] to "
        "4 Mar 2027" in body
    )
    assert "Examine these transactions under the RBI rules" in body


@pytest.mark.parametrize(
    ("how", "asks"),
    [
        (MoneyLeft.TAKEN_WITHOUT_VICTIM, True),
        (MoneyLeft.CREDENTIALS_TRICKED, True),
        (MoneyLeft.PAID_UNDER_THREAT, True),  # the 2026 rules cover it, the older ones don't
        (MoneyLeft.PAID_AFTER_DECEPTION, False),  # neither covers it
        (None, True),
    ],
)
def test_a_letter_for_a_fraud_into_2027_asks_for_the_newer_rules(how, asks):
    known = {"transaction_date": OLDER_FIRST, "last_transaction_date": NEWER_LAST}
    if how is not None:
        known["how_money_left"] = how
    _, body = bank_complaint(known)
    request = "Examine the transactions made on or after 1 Jan 2027 under the RBI"
    assert (request in body) is asks
    if asks:
        assert "which apply to them (para 3(2))." in body
    _, one_day = bank_complaint(known | {"last_transaction_date": OLDER_FIRST})
    assert request not in one_day
