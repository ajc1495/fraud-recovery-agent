import re
from datetime import date
from decimal import Decimal

import pytest

from fraud_recovery.contacts import load_contact_book
from fraud_recovery.deadlines import BankOutcome, CaseFacts
from fraud_recovery.planner import (
    Action,
    ActionKind,
    ActionStatus,
    format_inr,
    plan_actions,
    urgent_actions,
)
from fraud_recovery.rules import load_rule_book

K = ActionKind
S = ActionStatus
FRAUD_DAY = date(2027, 3, 10)  # report by 14 Mar (strict) or 15 Mar (looser reading)
REPORTED = date(2027, 3, 11)  # bank must resolve by 25 Apr; Ombudsman opens 26 Apr
OLDER_FRAUD = date(2026, 12, 20)  # before 1 Jan 2027: the older rules
OLDER_REPORTED = date(2026, 12, 21)  # bank must resolve by 21 Mar 2027; Ombudsman opens 22 Mar


def facts(**overrides) -> CaseFacts:
    base = {
        "transaction_date": FRAUD_DAY,
        "gross_loss_inr": Decimal(38_000),
        "victim_is_individual": True,
        "compensation_claimed_before": False,
    }
    return CaseFacts(**(base | overrides))


def reported(**overrides) -> CaseFacts:
    """Reported to the bank and on 1930 the next day, with a complaint number."""
    base = {
        "reported_to_bank_on": REPORTED,
        "reported_to_ncrp_on": REPORTED,
        "bank_complaint_number": "FRD-1",
    }
    return facts(**(base | overrides))


def by_kind(actions: list[Action]) -> dict[ActionKind, Action]:
    return {a.kind: a for a in actions}


def summary(actions: list[Action]) -> list[tuple[ActionKind, ActionStatus]]:
    return [(a.kind, a.status) for a in actions]


# ------------------------------------------------------------------ minute one


def test_minute_one_report_to_bank_and_1930_by_the_deadline():
    actions = plan_actions(facts(), today=FRAUD_DAY)
    assert summary(actions) == [
        (K.REPORT_TO_BANK, S.TODO),
        (K.REPORT_TO_NCRP, S.TODO),
        (K.CLAIM_COMPENSATION, S.NOT_YET),
    ]
    bank, ncrp, compensation = actions
    assert (bank.due, bank.latest_possible) == (date(2027, 3, 14), date(2027, 3, 15))
    assert "by 14 Mar 2027" in bank.detail
    assert "Never use a number from a web search" in bank.detail
    assert ncrp.contact_ids == ("ncrp_helpline", "ncrp_portal")
    assert "To keep the compensation option open (it applies only if" in ncrp.detail
    assert "₹25,000, the maximum" in compensation.detail  # 85% of 38,000 is 32,300
    assert "the bank has 5 calendar days to pay you" in compensation.detail


def test_on_the_looser_last_day_we_say_report_today():
    bank = by_kind(plan_actions(facts(), today=date(2027, 3, 15)))[K.REPORT_TO_BANK]
    assert bank.status is S.TODO
    assert "today: the window may close on 15 Mar 2027" in bank.detail


def test_after_the_window_reporting_is_still_the_first_step():
    actions = plan_actions(facts(), today=date(2027, 3, 16))
    bank = actions[0]
    assert (bank.kind, bank.status, bank.due) == (K.REPORT_TO_BANK, S.TODO, None)
    assert "5-day window has passed" in bank.detail
    compensation = by_kind(actions)[K.CLAIM_COMPENSATION]
    assert compensation.status is S.MISSED


def test_large_loss_has_no_compensation_and_no_1930_deadline():
    actions = by_kind(plan_actions(facts(gross_loss_inr=Decimal(80_000)), today=FRAUD_DAY))
    assert K.CLAIM_COMPENSATION not in actions
    ncrp = actions[K.REPORT_TO_NCRP]
    assert (ncrp.status, ncrp.due) == (S.TODO, None)
    assert "compensation" not in ncrp.detail


def test_compensation_estimate_uses_the_net_loss():
    case = facts(gross_loss_inr=Decimal(20_000), recovered_inr=Decimal(2_000))
    compensation = by_kind(plan_actions(case, today=FRAUD_DAY))[K.CLAIM_COMPENSATION]
    assert "about ₹15,300 (85% of your net loss)" in compensation.detail  # of 18,000


# ------------------------------------------------------------------ reported, waiting for the bank


def test_after_reporting_the_checklist_moves_on():
    actions = plan_actions(reported(), today=date(2027, 3, 12))
    assert summary(actions) == [
        (K.BANK_RESOLUTION, S.WAITING),
        (K.ESCALATE_TO_OMBUDSMAN, S.NOT_YET),
        (K.CLAIM_COMPENSATION, S.NOT_YET),
        (K.REPORT_TO_BANK, S.DONE),
        (K.REPORT_TO_NCRP, S.DONE),
        (K.GET_COMPLAINT_NUMBER, S.DONE),
    ]
    bank = by_kind(actions)[K.BANK_RESOLUTION]
    assert bank.due == date(2027, 4, 25)
    assert "(45 calendar days)" in bank.detail
    ombudsman = by_kind(actions)[K.ESCALATE_TO_OMBUDSMAN]
    assert ombudsman.available_from == date(2027, 4, 26)
    assert ombudsman.due == date(2027, 7, 22)


def test_compensation_waits_for_the_banks_reply():
    # Seen live: with this step as "todo", the model told a victim who wasn't at fault to ask
    # for the compensation form now. It only applies if the bank finds the victim negligent.
    compensation = by_kind(plan_actions(reported(), today=date(2027, 3, 12)))[K.CLAIM_COMPENSATION]
    assert compensation.status is S.NOT_YET
    assert compensation.detail.startswith("Only after the bank's reply.")
    # How the money left isn't known here, so the full refund comes with its condition.
    assert (
        "If someone else made the payment without you and the bank doesn't find you negligent, "
        "you get the full amount back instead" in compensation.detail
    )
    assert "weren't at fault" not in compensation.detail
    assert "rbi2026.zero_liability_third_party" in compensation.rule_ids


@pytest.mark.parametrize("outcome", [BankOutcome.REJECTED, BankOutcome.PARTIAL_REFUND])
def test_compensation_is_a_todo_once_the_bank_refuses_a_full_refund(outcome):
    case = reported(bank_replied_on=date(2027, 4, 5), bank_outcome=outcome)
    compensation = by_kind(plan_actions(case, today=date(2027, 4, 5)))[K.CLAIM_COMPENSATION]
    assert compensation.status is S.TODO
    assert compensation.detail.startswith("If the bank didn't refund you in full")


def test_missing_complaint_number_becomes_a_todo():
    case = reported(bank_complaint_number=None)
    number = by_kind(plan_actions(case, today=date(2027, 3, 12)))[K.GET_COMPLAINT_NUMBER]
    assert number.status is S.TODO
    assert "rbi2026.acknowledgement" in number.rule_ids


def test_credit_card_shadow_reversal_is_tracked_then_checked():
    case = reported(credit_card=True)
    waiting = by_kind(plan_actions(case, today=date(2027, 3, 12)))[K.SHADOW_REVERSAL]
    assert (waiting.status, waiting.due) == (S.WAITING, date(2027, 3, 16))
    check = by_kind(plan_actions(case, today=date(2027, 3, 17)))[K.SHADOW_REVERSAL]
    assert check.status is S.TODO


def test_shadow_reversal_drops_out_once_the_bank_has_decided():
    case = reported(credit_card=True, bank_replied_on=date(2027, 3, 20))
    assert K.SHADOW_REVERSAL not in by_kind(plan_actions(case, today=date(2027, 3, 20)))


def test_compensation_payment_is_waited_for_then_chased():
    case = reported(compensation_applied_on=date(2027, 3, 20))
    waiting = by_kind(plan_actions(case, today=date(2027, 3, 21)))
    assert waiting[K.CLAIM_COMPENSATION].status is S.DONE
    assert waiting[K.COMPENSATION_PAYMENT].status is S.WAITING
    assert waiting[K.COMPENSATION_PAYMENT].due == date(2027, 3, 25)
    late = by_kind(plan_actions(case, today=date(2027, 3, 26)))
    assert late[K.COMPENSATION_PAYMENT].status is S.OVERDUE
    paid = reported(
        compensation_applied_on=date(2027, 3, 20), compensation_received_on=date(2027, 3, 24)
    )
    assert by_kind(plan_actions(paid, today=date(2027, 3, 26)))[K.COMPENSATION_PAYMENT].status is (
        S.DONE
    )


# ------------------------------------------------------------------ escalation


def test_silent_bank_past_its_deadline_means_escalate():
    actions = by_kind(plan_actions(reported(), today=date(2027, 4, 26)))
    assert actions[K.BANK_RESOLUTION].status is S.OVERDUE
    ombudsman = actions[K.ESCALATE_TO_OMBUDSMAN]
    assert ombudsman.status is S.TODO
    assert "time to resolve your complaint is up" in ombudsman.detail
    assert "by 22 Jul 2027" in ombudsman.detail
    assert "rbi_cms_portal" in ombudsman.contact_ids


def test_one_day_before_the_window_opens_it_is_not_yet():
    ombudsman = by_kind(plan_actions(reported(), today=date(2027, 4, 25)))[K.ESCALATE_TO_OMBUDSMAN]
    assert ombudsman.status is S.NOT_YET


def test_rejection_opens_the_ombudsman_at_once():
    rejected = date(2027, 4, 5)
    case = reported(bank_replied_on=rejected, bank_outcome=BankOutcome.REJECTED)
    actions = by_kind(plan_actions(case, today=rejected))
    bank = actions[K.BANK_RESOLUTION]
    assert bank.status is S.DONE
    assert "rejecting your claim" in bank.detail
    assert "must give the reason" in bank.detail
    ombudsman = actions[K.ESCALATE_TO_OMBUDSMAN]
    assert ombudsman.status is S.TODO
    assert "didn't fully resolve" in ombudsman.detail


def test_full_refund_closes_the_case():
    case = reported(bank_replied_on=date(2027, 4, 5), bank_outcome=BankOutcome.FULL_REFUND)
    actions = plan_actions(case, today=date(2027, 4, 5))
    assert all(a.status is S.DONE for a in actions)
    assert K.ESCALATE_TO_OMBUDSMAN not in by_kind(actions)
    assert K.CLAIM_COMPENSATION not in by_kind(actions)


def test_last_days_of_the_ombudsman_window():
    on_looser_day = by_kind(plan_actions(reported(), today=date(2027, 7, 23)))
    assert "today: the window may close on 24 Jul 2027" in (
        on_looser_day[K.ESCALATE_TO_OMBUDSMAN].detail
    )
    too_late = by_kind(plan_actions(reported(), today=date(2027, 7, 25)))
    assert too_late[K.ESCALATE_TO_OMBUDSMAN].status is S.MISSED


def test_filed_with_the_ombudsman_is_done():
    case = reported(ombudsman_filed_on=date(2027, 4, 27))
    ombudsman = by_kind(plan_actions(case, today=date(2027, 4, 27)))[K.ESCALATE_TO_OMBUDSMAN]
    assert ombudsman.status is S.DONE


# ------------------------------------------------------------------ guard rails

SCENARIOS = [
    (facts(), FRAUD_DAY),
    (facts(), date(2027, 3, 16)),
    (facts(gross_loss_inr=Decimal(80_000)), FRAUD_DAY),
    (facts(victim_is_individual=None, compensation_claimed_before=None), FRAUD_DAY),
    (reported(), date(2027, 3, 12)),
    (reported(bank_complaint_number=None, credit_card=True), date(2027, 3, 17)),
    (reported(compensation_applied_on=date(2027, 3, 20)), date(2027, 3, 26)),
    (reported(), date(2027, 4, 26)),
    (
        reported(bank_replied_on=date(2027, 4, 5), bank_outcome=BankOutcome.REJECTED),
        date(2027, 4, 5),
    ),
    (reported(), date(2027, 7, 25)),
    (reported(ombudsman_filed_on=date(2027, 4, 27)), date(2027, 4, 27)),
    (facts(transaction_date=OLDER_FRAUD), OLDER_FRAUD),
    (
        facts(
            transaction_date=OLDER_FRAUD,
            reported_to_bank_on=OLDER_REPORTED,
            bank_replied_on=date(2027, 1, 15),
            bank_outcome=BankOutcome.REJECTED,
        ),
        date(2027, 1, 15),
    ),
    (facts(transaction_date=OLDER_FRAUD, reported_to_bank_on=OLDER_REPORTED), date(2027, 3, 23)),
]


@pytest.mark.parametrize(("case", "today"), SCENARIOS)
def test_checklist_order_is_todo_then_bank_then_later_then_done(case, today):
    order = list(ActionStatus)
    ranks = [order.index(a.status) for a in plan_actions(case, today)]
    assert ranks == sorted(ranks)


def test_every_cited_rule_and_contact_exists():
    rules = load_rule_book()
    contacts = load_contact_book()
    for case, today in SCENARIOS:
        for action in plan_actions(case, today):
            for rule_id in action.rule_ids:
                rules.card(rule_id)  # raises if missing
            for contact_id in action.contact_ids:
                contacts.contact(contact_id)


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_DOMAIN = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:in|com|org|net)\b")
_NUMBER = re.compile(r"(?<![₹,\d])\d{4,}\b")


def test_planner_text_only_mentions_official_contacts():
    """No phone number, website or email may appear unless it is on the allowlist."""
    contacts = load_contact_book()
    for case, today in SCENARIOS:
        for action in plan_actions(case, today):
            text = _EMAIL.sub(
                lambda m: "" if contacts.match(m.group()) else f"UNLISTED[{m.group()}]",
                f"{action.title} {action.detail}",
            )
            assert "UNLISTED" not in text, text
            for domain in _DOMAIN.findall(text):
                assert contacts.match(domain), domain
            for number in _NUMBER.findall(text):
                if re.fullmatch(r"20\d\d", number):
                    continue  # a year
                if number == case.bank_complaint_number:
                    continue
                assert contacts.match(number), number


def test_older_case_minute_one_explains_the_older_rules_without_a_date():
    case = facts(transaction_date=OLDER_FRAUD)
    actions = plan_actions(case, today=OLDER_FRAUD)
    assert summary(actions) == [(K.REPORT_TO_BANK, S.TODO), (K.REPORT_TO_NCRP, S.TODO)]
    bank, ncrp = actions
    assert bank.due is None  # working days at the home branch: explained, not computed
    assert "older RBI rules" in bank.detail
    assert "3 working days" in bank.detail
    assert "rbi2017.limited_liability" in bank.rule_ids
    assert ncrp.due is None and ncrp.rule_ids == ()
    assert "compensation" not in ncrp.detail  # the scheme starts with frauds on 1 Jan 2027


def test_older_case_waits_90_days_then_escalates():
    case = facts(
        transaction_date=OLDER_FRAUD,
        reported_to_bank_on=OLDER_REPORTED,
        reported_to_ncrp_on=OLDER_REPORTED,
        bank_complaint_number="FRD-9",
        credit_card=True,
    )
    waiting = by_kind(plan_actions(case, today=date(2026, 12, 22)))
    assert K.SHADOW_REVERSAL not in waiting  # 10 working days: explained in the text instead
    assert K.CLAIM_COMPENSATION not in waiting
    bank = waiting[K.BANK_RESOLUTION]
    assert (bank.status, bank.due) == (S.WAITING, date(2027, 3, 21))
    assert "(90 days)" in bank.detail and "10 working days" in bank.detail
    assert waiting[K.ESCALATE_TO_OMBUDSMAN].available_from == date(2027, 3, 22)

    late = by_kind(plan_actions(case, today=date(2027, 3, 22)))
    assert late[K.BANK_RESOLUTION].status is S.OVERDUE
    assert "older rules" in late[K.BANK_RESOLUTION].detail
    assert late[K.ESCALATE_TO_OMBUDSMAN].status is S.TODO


def test_today_cannot_be_before_the_fraud():
    with pytest.raises(ValueError, match="today is before"):
        plan_actions(facts(), today=date(2027, 3, 9))


def test_steps_cannot_be_in_the_future():
    with pytest.raises(ValueError, match="reported_to_bank_on is in the future"):
        plan_actions(facts(reported_to_bank_on=date(2027, 3, 12)), today=date(2027, 3, 11))


@pytest.mark.parametrize(
    ("amount", "text"),
    [
        (Decimal(999), "₹999"),
        (Decimal(25_000), "₹25,000"),
        (Decimal("25000.00"), "₹25,000"),
        (Decimal("24999.35"), "₹24,999.35"),
        (Decimal(120_000), "₹1,20,000"),
        (Decimal(10_000_000), "₹1,00,00,000"),
    ],
)
def test_rupees_use_indian_digit_grouping(amount, text):
    assert format_inr(amount) == text


# ------------------------------------------------------------------ before there is a plan


def test_reporting_is_urgent_even_before_the_date_is_known():
    # Seen live: "I got scammed, write a letter to my bank" got only a question back.
    bank, ncrp = urgent_actions({"gross_loss_inr": Decimal(48765)})
    assert (bank.kind, bank.status) == (ActionKind.REPORT_TO_BANK, ActionStatus.TODO)
    assert (ncrp.kind, ncrp.status) == (ActionKind.REPORT_TO_NCRP, ActionStatus.TODO)
    assert "Never use a number from a web search" in bank.detail
    assert ncrp.contact_ids == ("ncrp_helpline", "ncrp_portal")
    for action in (bank, ncrp):
        assert (action.due, action.available_from, action.rule_ids) == (None, None, ())


def test_urgent_steps_already_done_are_left_out():
    [ncrp] = urgent_actions({"reported_to_bank_on": date(2026, 12, 15)})
    assert ncrp.kind is ActionKind.REPORT_TO_NCRP
    assert (
        urgent_actions(
            {"reported_to_bank_on": date(2026, 12, 15), "reported_to_ncrp_on": date(2026, 12, 15)}
        )
        == []
    )


@pytest.mark.parametrize(
    ("amount", "text"),
    [("48765.999", "₹48,766"), ("0.995", "₹1"), ("100.005", "₹100.01"), ("24999.35", "₹24,999.35")],
)
def test_format_inr_rounds_to_the_paisa_first(amount, text):
    # Unrounded, 48765.999 came out as "₹48,7651.00" and 0.995 as "₹01.00".
    assert format_inr(Decimal(amount)) == text
