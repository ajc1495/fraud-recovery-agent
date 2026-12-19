"""How the money left decides whether RBI's liability rules cover the loss, and everything after.

2026 Directions, para 4(15A): a fraudulent EBT is one made by a third party with credentials
obtained by fraud, one the customer made under coercion or duress, or any unauthorised one. The
2017 circular covers only unauthorised transactions (para 2). A payment the victim chose to make
because of a lie is in neither (our reading; the texts don't mention it). And within the 2026
rules, the 5-day zero liability (para 76M) is only for unauthorised ones: a payment made under
threat is a fraud the bank must decide, but not one refunded just for reporting in time.
"""

from datetime import date
from decimal import Decimal

import pytest

from fraud_recovery.case import Case
from fraud_recovery.case_file import render_case_file
from fraud_recovery.deadlines import (
    CaseFacts,
    DeadlineKind,
    MoneyLeft,
    compensation_eligibility,
    compute_deadlines,
    liability_rules_cover,
    rules_cover,
)
from fraud_recovery.letters import bank_complaint
from fraud_recovery.planner import ActionKind, ActionStatus, plan_actions

M = MoneyLeft
NEW = date(2027, 1, 3)  # the 2026 Directions
OLD = date(2026, 12, 14)  # the 2017 circular
TODAY_NEW = date(2027, 1, 4)
TODAY_OLD = date(2026, 12, 16)


def facts(when=NEW, **more) -> CaseFacts:
    base = {
        "transaction_date": when,
        "gross_loss_inr": Decimal(40_000),
        "victim_is_individual": True,
    }
    return CaseFacts(**(base | more))


def plan(when=NEW, today=TODAY_NEW, **more):
    return {a.kind: a for a in plan_actions(facts(when, **more), today)}


# ------------------------------------------------------------------ the rule itself


@pytest.mark.parametrize(
    ("how", "older", "covered"),
    [
        (None, False, None),
        (M.TAKEN_WITHOUT_VICTIM, False, True),
        (M.TAKEN_WITHOUT_VICTIM, True, True),
        (M.CREDENTIALS_TRICKED, False, True),  # 4(15A)(a), though likely negligence
        (M.CREDENTIALS_TRICKED, True, True),  # unauthorised, though negligence (para 7(i))
        (M.PAID_UNDER_THREAT, False, True),  # 4(15A)(b): coercion or duress
        (M.PAID_UNDER_THREAT, True, False),  # the 2017 circular: only unauthorised
        (M.PAID_UNDER_THREAT, None, None),  # no date yet: depends on the rules
        (M.PAID_AFTER_DECEPTION, False, False),
        (M.PAID_AFTER_DECEPTION, True, False),
        (M.PAID_AFTER_DECEPTION, None, False),
    ],
)
def test_which_payments_the_liability_rules_cover(how, older, covered):
    assert rules_cover(how, older) is covered


def test_coverage_from_the_facts():
    assert liability_rules_cover(facts(how_money_left=M.PAID_UNDER_THREAT)) is True
    assert liability_rules_cover(facts(OLD, how_money_left=M.PAID_UNDER_THREAT)) is False
    assert liability_rules_cover(facts()) is None


# ------------------------------------------------------------------ deadlines and compensation


def test_an_uncovered_payment_has_no_liability_deadlines_but_keeps_the_ombudsman():
    case = facts(
        how_money_left=M.PAID_AFTER_DECEPTION,
        reported_to_bank_on=NEW,
        credit_card=True,
        compensation_claimed_before=False,
    )
    [ombudsman] = compute_deadlines(case)
    assert ombudsman.kind is DeadlineKind.OMBUDSMAN_COMPLAINT
    # The Ombudsman scheme's own 30 days (not the 45 of para 76Q): reported 3 Jan → from 3 Feb.
    assert ombudsman.opens_on == date(2027, 2, 3)
    assert "rbi2026.resolution_time" not in ombudsman.rule_ids


def test_a_covered_payment_keeps_every_deadline():
    kinds = {d.kind for d in compute_deadlines(facts(how_money_left=M.PAID_UNDER_THREAT))}
    assert DeadlineKind.REPORT_TO_BANK in kinds


def test_compensation_is_blocked_for_a_deceived_payment():
    eligibility = compensation_eligibility(
        facts(how_money_left=M.PAID_AFTER_DECEPTION, compensation_claimed_before=False),
        TODAY_NEW,
    )
    assert eligibility.status == "not_eligible"
    assert "likely isn't one" in eligibility.reasons[0]


# ------------------------------------------------------------------ the plan


def test_a_deceived_payment_is_told_plainly_that_a_refund_is_unlikely():
    steps = plan(how_money_left=M.PAID_AFTER_DECEPTION)
    bank = steps[ActionKind.REPORT_TO_BANK]
    assert bank.status is ActionStatus.TODO and bank.due is None
    assert "You made this payment yourself after being deceived" in bank.detail
    assert "the bank may not have to refund you" in bank.detail
    assert "full amount back" not in bank.detail
    assert bank.rule_ids == ("rbi2026.fraudulent_transaction", "rbi2026.unauthorised_transaction")
    assert steps[ActionKind.REPORT_TO_NCRP].rule_ids == ()
    assert ActionKind.CLAIM_COMPENSATION not in steps


def test_a_deceived_payment_after_reporting_has_no_bank_deadline_from_the_liability_rules():
    steps = plan(how_money_left=M.PAID_AFTER_DECEPTION, reported_to_bank_on=NEW)
    assert ActionKind.BANK_RESOLUTION not in steps
    assert "Ask the bank for a complaint number" in steps[ActionKind.GET_COMPLAINT_NUMBER].detail
    assert steps[ActionKind.ESCALATE_TO_OMBUDSMAN].available_from == date(2027, 2, 3)


def test_a_payment_under_threat_before_2027_is_not_covered():
    bank = plan(OLD, TODAY_OLD, how_money_left=M.PAID_UNDER_THREAT)[ActionKind.REPORT_TO_BANK]
    assert "You made this payment yourself under threat" in bank.detail
    assert "cover only payments you didn't authorise" in bank.detail
    assert bank.rule_ids == ("rbi2017.scope",)


def test_a_payment_under_threat_from_2027_is_a_fraud_but_not_one_refunded_for_reporting_in_time():
    # Seen live: a "digital arrest" victim was told "report within 5 days and you get the full
    # amount back". That zero liability (76M) is for payments the customer didn't authorise.
    steps = plan(how_money_left=M.PAID_UNDER_THREAT)
    bank = steps[ActionKind.REPORT_TO_BANK]
    assert "count a payment you made under threat as a fraud" in bank.detail
    assert "so it likely doesn't cover this one" in bank.detail
    assert "full amount back only if the bank was at fault" in bank.detail
    assert "gets you the full amount back" not in bank.detail
    # The window stays for compensation (a ₹40,000 loss), which needs a report within 5 days.
    assert bank.due == date(2027, 1, 7)
    assert "It is also a condition for compensation" in bank.detail
    assert {"rbi2026.fraudulent_transaction", "rbi2026.zero_liability_bank_negligence"} <= set(
        bank.rule_ids
    )
    [deadline] = [d for d in compute_deadlines(facts(how_money_left=M.PAID_UNDER_THREAT))
                  if d.kind is DeadlineKind.REPORT_TO_BANK]  # fmt: skip
    assert "rbi2026.zero_liability_third_party" not in deadline.rule_ids


def test_without_compensation_a_payment_under_threat_has_no_5_day_window():
    big = {"how_money_left": M.PAID_UNDER_THREAT, "gross_loss_inr": Decimal(85_000)}
    assert DeadlineKind.REPORT_TO_BANK not in {d.kind for d in compute_deadlines(facts(**big))}
    bank = plan(**big)[ActionKind.REPORT_TO_BANK]
    assert bank.status is ActionStatus.TODO and bank.due is None
    assert "Report now." in bank.detail and "compensation" not in bank.detail


def test_the_compensation_step_doesnt_promise_a_threatened_victim_the_full_amount():
    steps = plan(how_money_left=M.PAID_UNDER_THREAT, reported_to_bank_on=NEW,
                 reported_to_ncrp_on=NEW, compensation_claimed_before=False)  # fmt: skip
    compensation = steps[ActionKind.CLAIM_COMPENSATION]
    assert compensation.status is ActionStatus.NOT_YET
    assert "If the bank was at fault, you get the full amount back instead" in compensation.detail
    assert "If you weren't at fault" not in compensation.detail
    assert "rbi2026.zero_liability_third_party" not in compensation.rule_ids


def test_the_compensation_step_for_a_payment_taken_without_the_victim():
    steps = plan(how_money_left=M.TAKEN_WITHOUT_VICTIM, reported_to_bank_on=NEW,
                 reported_to_ncrp_on=NEW, compensation_claimed_before=False)  # fmt: skip
    compensation = steps[ActionKind.CLAIM_COMPENSATION]
    assert (
        "If the bank doesn't find you negligent, you get the full amount back instead"
        in compensation.detail
    )
    assert "rbi2026.burden_of_proof" in compensation.rule_ids


CONDITION = "If someone else made the payment without you, and you gave no one a code, PIN or"


@pytest.mark.parametrize(("when", "today"), [(NEW, TODAY_NEW), (OLD, TODAY_OLD)])
def test_while_unknown_the_full_refund_comes_with_its_condition(when, today):
    # "If it wasn't your fault, you get the full amount back" read as a promise to a victim who
    # paid under threat: they believe it wasn't their fault. So the condition is spelled out.
    unknown = plan(when, today)
    taken = plan(when, today, how_money_left=M.TAKEN_WITHOUT_VICTIM)
    assert unknown.keys() == taken.keys()
    for kind in unknown:  # the same steps and dates; only the wording differs
        assert (unknown[kind].status, unknown[kind].due) == (taken[kind].status, taken[kind].due)
    assert CONDITION in unknown[ActionKind.REPORT_TO_BANK].detail
    assert CONDITION not in taken[ActionKind.REPORT_TO_BANK].detail
    for steps in (unknown, taken):
        assert "wasn't your fault" not in steps[ActionKind.REPORT_TO_BANK].detail


def test_in_the_window_the_full_refund_holds_unless_the_bank_proves_negligence():
    bank = plan(how_money_left=M.TAKEN_WITHOUT_VICTIM)[ActionKind.REPORT_TO_BANK]
    assert bank.detail.endswith(
        "Report by 7 Jan 2027. Reporting within 5 calendar days of the fraud gets you the full "
        "amount back, unless the bank proves you were negligent. It is also a condition for "
        "compensation if the bank finds you negligent."
    )
    assert "rbi2026.burden_of_proof" in bank.rule_ids  # 76K: the burden is on the bank


def test_after_the_window_the_bank_at_fault_still_means_a_full_refund():
    # 76L applies "irrespective of whether the customer reported": a late victim isn't out of
    # options, and must not be told only that "the bank's policy decides".
    bank = plan(today=date(2027, 1, 20), how_money_left=M.TAKEN_WITHOUT_VICTIM)[
        ActionKind.REPORT_TO_BANK
    ]
    assert bank.due is None
    assert "if the bank was at fault, you still get the full amount back" in bank.detail
    assert "rbi2026.zero_liability_bank_negligence" in bank.rule_ids


def test_the_older_rules_cap_liability_per_transaction_and_keep_the_bank_at_fault_route():
    bank = plan(OLD, TODAY_OLD, how_money_left=M.TAKEN_WITHOUT_VICTIM)[ActionKind.REPORT_TO_BANK]
    assert "your liability is capped per transaction (₹5,000 to ₹25,000" in bank.detail
    assert "If the bank was at fault, you have zero liability whenever you report." in bank.detail
    assert "rbi2017.zero_liability_bank_negligence" in bank.rule_ids  # para 6(i)


def test_a_code_tricked_out_of_the_victim_counts_as_negligence_under_both_rules():
    new = plan(how_money_left=M.CREDENTIALS_TRICKED)[ActionKind.REPORT_TO_BANK]
    assert "count giving someone a code, PIN or password as negligence" in new.detail
    assert "unless the bank was also at fault" in new.detail
    assert "rbi2026.zero_liability_bank_negligence" in new.rule_ids
    assert "apart from what the compensation scheme covers" in new.detail
    assert new.due is not None  # still: report within the window, for compensation
    assert "rbi2026.zero_liability_third_party" not in new.rule_ids  # negligence, not a breach
    big = plan(how_money_left=M.CREDENTIALS_TRICKED, gross_loss_inr=Decimal(85_000))
    big_bank = big[ActionKind.REPORT_TO_BANK]
    assert big_bank.due is None and "Report now." in big_bank.detail
    assert "compensation" not in big_bank.detail
    assert {"rbi2026.customer_negligence", "rbi2026.customer_negligence_liability"} <= set(
        new.rule_ids
    )
    old = plan(OLD, TODAY_OLD, how_money_left=M.CREDENTIALS_TRICKED)[ActionKind.REPORT_TO_BANK]
    assert "unless the bank was also at fault, the loss up to your report is yours" in old.detail
    assert {"rbi2017.customer_negligence_liability", "rbi2017.zero_liability_bank_negligence"} <= (
        set(old.rule_ids)
    )
    assert "zero liability" not in old.detail


def test_a_deceived_payment_before_2027_is_told_the_older_rules_likely_dont_cover_it():
    bank = plan(OLD, TODAY_OLD, how_money_left=M.PAID_AFTER_DECEPTION)[ActionKind.REPORT_TO_BANK]
    assert "You made this payment yourself after being deceived." in bank.detail
    assert "The older RBI rules (frauds before 1 Jan 2027) cover only payments" in bank.detail
    assert bank.rule_ids == ("rbi2017.scope",)


# ------------------------------------------------------------------ the case file


def test_the_case_file_asks_for_it_while_unknown():
    text = render_case_file(Case(today=TODAY_NEW, known={"gross_loss_inr": Decimal(40_000)}))
    assert "Not known yet: how_money_left. If the victim's own words already say it" in text
    assert "Otherwise ask, before saying the bank must refund" in text


def test_the_case_file_warns_when_the_rules_dont_cover_it():
    case = Case(today=TODAY_NEW)
    case.record({"transaction_date": "2027-01-03", "gross_loss_inr": 40000,
                 "how_money_left": "paid_after_deception"})  # fmt: skip
    text = render_case_file(case)
    assert "RBI's liability rules likely don't cover this payment" in text
    assert "Tell the victim this once, kindly" in text  # silence leaves them counting on a refund
    assert "Never say the bank must refund it or that compensation applies" in text
    assert "Not known yet: how_money_left" not in text
    case.record({"how_money_left": "taken_without_victim"})
    assert "likely don't cover" not in render_case_file(case)


def test_the_case_file_tells_the_model_to_warn_a_threatened_victim():
    case = Case(today=TODAY_NEW)
    case.record({"transaction_date": "2027-01-03", "gross_loss_inr": 85000,
                 "how_money_left": "paid_under_threat"})  # fmt: skip
    text = render_case_file(case)
    assert "RBI's rules count it as a fraud, but their 5-day zero-liability rule" in text
    assert "Tell the victim this once, kindly" in text
    assert "Never say that reporting in time gets them the full amount back" in text
    assert "gets you the full amount back" not in text


def test_the_case_file_says_why_the_older_rules_dont_cover_a_threatened_payment():
    case = Case(today=TODAY_OLD)
    case.record({"transaction_date": "2026-12-14", "gross_loss_inr": 40000,
                 "how_money_left": "paid_under_threat"})  # fmt: skip
    text = render_case_file(case)
    assert (
        "the victim made it themselves, and the older rules cover only payments the customer "
        "didn't authorise." in text
    )


# ------------------------------------------------------------------ the letter


@pytest.mark.parametrize(
    ("how", "sentence"),
    [
        (M.TAKEN_WITHOUT_VICTIM, "I did not make or authorise this transaction."),
        (M.CREDENTIALS_TRICKED, "It was made by someone else, using details obtained from me by"),
        (M.PAID_UNDER_THREAT, "I made this payment myself, under threat from a third party."),
    ],
)
def test_the_letter_says_how_the_money_left_and_cites_the_rules_when_covered(how, sentence):
    _, body = bank_complaint({"transaction_date": NEW, "gross_loss_inr": Decimal(40000),
                              "how_money_left": how})  # fmt: skip
    assert sentence in body
    assert "(para 76Q)" in body
    assert "OTP" not in body  # the answer says nothing about an OTP, so neither does the letter


@pytest.mark.parametrize(
    "known",
    [
        {"transaction_date": NEW, "how_money_left": M.PAID_AFTER_DECEPTION},
        {"transaction_date": OLD, "how_money_left": M.PAID_UNDER_THREAT},
        {"how_money_left": M.PAID_AFTER_DECEPTION},  # no date yet: still not covered
    ],
)
def test_an_uncovered_letter_asks_for_help_and_claims_no_right_to_a_refund(known):
    _, body = bank_complaint(known | {"gross_loss_inr": Decimal(40000)})
    assert "I made this payment myself" in body
    assert "Tell me in writing what you can do to help recover the money" in body
    for claim in ("para", "reverse", "shadow", "liable", "Directions", "circular"):
        assert claim not in body, claim
