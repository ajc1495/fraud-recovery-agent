"""Action planner: turns the facts of a case into the victim's ordered checklist.

Everything here is deterministic. The planner decides *what* the victim should do and *by when*;
from M2 on, the LLM only explains the plan in the victim's own words and language. Every action
cites the rule cards it relies on and the official contacts it points to, so nothing in the
checklist comes from a model's memory.

The checklist always shows the whole case: what to do now, what the bank owes and by when, what
becomes possible later, and what is already done.
"""

from collections.abc import Mapping
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict

from fraud_recovery.deadlines import (
    COMPENSATION_CAP,
    BankOutcome,
    CaseFacts,
    Deadline,
    DeadlineKind,
    MoneyLeft,
    ReportingWindow,
    compensation_eligibility,
    compensation_may_apply,
    compute_deadlines,
    format_day,
    is_older_rules_case,
    later_payments_under_new_rules,
    liability_rules_cover,
    reporting_window,
    resolution_days,
    third_party_zero_liability_may_apply,
)


class ActionKind(StrEnum):
    """Every step the checklist knows about, in the order a case usually goes through them."""

    REPORT_TO_BANK = "report_to_bank"
    REPORT_TO_NCRP = "report_to_ncrp"
    GET_COMPLAINT_NUMBER = "get_complaint_number"
    CLAIM_COMPENSATION = "claim_compensation"
    BANK_RESOLUTION = "bank_resolution"
    SHADOW_REVERSAL = "shadow_reversal"
    COMPENSATION_PAYMENT = "compensation_payment"
    ESCALATE_TO_OMBUDSMAN = "escalate_to_ombudsman"


class ActionStatus(StrEnum):
    """Listed in the order the checklist shows them."""

    TODO = "todo"  # the victim should do this now
    OVERDUE = "overdue"  # the bank missed its deadline
    WAITING = "waiting"  # the bank must act by `due`; nothing for the victim to do yet
    NOT_YET = "not_yet"  # possible later: from `available_from`, or after earlier steps
    MISSED = "missed"  # the window has closed
    DONE = "done"


class Action(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: ActionKind
    status: ActionStatus
    title: str
    detail: str
    due: date | None = None
    latest_possible: date | None = None
    available_from: date | None = None
    rule_ids: tuple[str, ...] = ()
    contact_ids: tuple[str, ...] = ()


def plan_actions(facts: CaseFacts, today: date) -> list[Action]:
    """The victim's checklist for this case, most urgent first."""
    deadlines = {d.kind: d for d in compute_deadlines(facts)}
    _check_today(facts, today)
    candidates = [
        _report_to_bank(facts, deadlines.get(DeadlineKind.REPORT_TO_BANK), today),
        _report_to_ncrp(facts, deadlines.get(DeadlineKind.REPORT_TO_NCRP), today),
        _complaint_number(facts),
        _claim_compensation(facts, today),
        _bank_resolution(facts, deadlines.get(DeadlineKind.BANK_RESOLUTION), today),
        _shadow_reversal(facts, deadlines.get(DeadlineKind.SHADOW_REVERSAL), today),
        _compensation_payment(facts, deadlines.get(DeadlineKind.COMPENSATION_PAYMENT), today),
        _ombudsman(facts, deadlines.get(DeadlineKind.OMBUDSMAN_COMPLAINT), today),
    ]
    return sorted((a for a in candidates if a is not None), key=_sort_key)


def urgent_actions(known: Mapping[str, Any]) -> list[Action]:
    """What is urgent whatever the dates, for a case without a plan yet (no date or amount).

    Seen live: a victim wrote "I got scammed, write a letter to my bank" with no date. With no
    plan, the model had nothing to say but a question. Reporting to the bank and to 1930 doesn't
    depend on any date, so it is never held back for one.
    """
    actions = []
    if known.get("reported_to_bank_on") is None:
        actions.append(
            Action(
                kind=ActionKind.REPORT_TO_BANK,
                status=ActionStatus.TODO,
                title="Report the fraud to your bank and block your card, UPI and net banking",
                detail=(
                    f"{_HOW_TO_REACH_BANK} Report now: how much you get back can depend on how "
                    "quickly you report."
                ),
            )
        )
    if known.get("reported_to_ncrp_on") is None:
        actions.append(
            Action(
                kind=ActionKind.REPORT_TO_NCRP,
                status=ActionStatus.TODO,
                title="Report the fraud on 1930 or cybercrime.gov.in",
                detail=_NCRP_DETAIL,
                contact_ids=("ncrp_helpline", "ncrp_portal"),
            )
        )
    return actions


_STATUS_ORDER = {status: i for i, status in enumerate(ActionStatus)}
_KIND_ORDER = {kind: i for i, kind in enumerate(ActionKind)}


def _sort_key(action: Action) -> tuple[int, date, int]:
    when = action.due or action.available_from or date.max
    return _STATUS_ORDER[action.status], when, _KIND_ORDER[action.kind]


def _check_today(facts: CaseFacts, today: date) -> None:
    if today < facts.transaction_date:
        raise ValueError("today is before the transaction date")
    if today < facts.final_transaction_date:
        raise ValueError("last_transaction_date is in the future")
    for name, when in facts.event_dates().items():
        if when > today:
            raise ValueError(f"{name} is in the future")


# ------------------------------------------------------------------ formatting


def format_inr(amount: Decimal) -> str:
    """Rupees with Indian digit grouping: ₹1,20,000 or ₹24,999.35.

    Rounded to the paisa first: unrounded, ₹48,765.999 came out as "₹48,7651.00".
    """
    amount = amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    whole = int(amount)
    paise = amount - whole
    digits = str(whole)
    head, groups = digits[:-3], [digits[-3:]]
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    text = "₹" + ",".join(groups)
    if paise:
        text += f"{paise:.2f}".removeprefix("0")
    return text


def _when(deadline: Deadline, today: date) -> str:
    """'by 14 Mar 2027', or 'today' once only the looser reading is left."""
    if today <= deadline.due:
        return f"by {format_day(deadline.due)}"
    return f"today: the window may close on {format_day(deadline.latest_possible)}"


# ------------------------------------------------------------------ the steps

_HOW_TO_REACH_BANK = (
    "Use the 24x7 number on the back of your card, or the report-fraud option in your bank's "
    "official app or website. Never use a number from a web search, social media or a caller."
)


_OLDER_REPORTING_RULES = (
    "rbi2017.applicability",
    "rbi2017.reporting_and_alerts",
    "rbi2017.zero_liability_third_party",
    "rbi2017.limited_liability",
    "rbi2017.bank_policy_after_7_days",
    "rbi2017.working_days",
)


def _report_to_bank(facts: CaseFacts, deadline: Deadline | None, today: date) -> Action:
    kind = ActionKind.REPORT_TO_BANK
    if facts.reported_to_bank_on is not None:
        return Action(
            kind=kind,
            status=ActionStatus.DONE,
            title="Reported the fraud to your bank",
            detail=f"Reported on {format_day(facts.reported_to_bank_on)}.",
            rule_ids=(
                deadline.rule_ids
                if deadline
                else _scope_rules(facts)
                if liability_rules_cover(facts) is False
                else _OLDER_REPORTING_RULES
            ),
        )
    title = "Report the fraud to your bank and block your card, UPI and net banking"
    if liability_rules_cover(facts) is False:
        return Action(
            kind=kind,
            status=ActionStatus.TODO,
            title=title,
            detail=(
                f"{_HOW_TO_REACH_BANK} Report now, so the bank can stop any further loss, and keep "
                f"the complaint number. {_not_covered(facts)}"
            ),
            rule_ids=_scope_rules(facts),
        )
    shared_code = facts.how_money_left is MoneyLeft.CREDENTIALS_TRICKED
    if is_older_rules_case(facts):  # a fraud before 1 Jan 2027: counted in working days
        older = "This fraud happened before 1 Jan 2027, so the older RBI rules apply."
        newer: tuple[str, ...] = ()
        if later_payments_under_new_rules(facts):
            older = (
                "This fraud began before 1 Jan 2027, so the older RBI rules apply to the payments "
                f"before that day. {_NEWER_RULES_TOO}"
            )
            newer = _NEWER_RULES_TOO_RULES
        if shared_code:
            return Action(
                kind=kind,
                status=ActionStatus.TODO,
                title=title,
                detail=(
                    f"{_HOW_TO_REACH_BANK} Report now. {older} When a code, PIN or password you "
                    "gave someone was used, they count it as negligence: unless the bank was also "
                    "at fault, the loss up to your report is yours, and any loss after you report "
                    "is the bank's."
                ),
                rule_ids=_OLDER_REPORTING_RULES
                + (
                    "rbi2017.customer_negligence_liability",
                    "rbi2017.zero_liability_bank_negligence",
                )
                + newer,
            )
        return Action(
            kind=kind,
            status=ActionStatus.TODO,
            title=title,
            detail=(
                f"{_HOW_TO_REACH_BANK} Report now. {older} "
                + _if_made_without_you(
                    facts,
                    "reporting within 3 working days of the bank's alert means zero liability; "
                    "within 4 to 7 working days, your liability is capped per transaction (₹5,000 "
                    "to ₹25,000, depending on the account); after that, the bank's policy decides.",
                )
                + " If the bank was at fault, you have zero liability whenever you report."
            ),
            rule_ids=_OLDER_REPORTING_RULES + ("rbi2017.zero_liability_bank_negligence",) + newer,
        )
    # The 2026 rules. There is no 5-day window when neither its zero liability nor compensation
    # can apply (deadline None): then it's simply "report now". Each payment has its own 5 days,
    # so past the first payment's, a later one's may still be open: then it's "report today".
    state = reporting_window(facts, today) if deadline is not None else ReportingWindow.CLOSED
    window = deadline if state is ReportingWindow.OPEN else None
    later_only = state is ReportingWindow.LATER_ONLY
    when = _when(window, today) if window is not None else "today" if later_only else "now"
    compensation = (
        deadline is not None
        and state is not ReportingWindow.CLOSED
        and "rbi2026.compensation" in deadline.rule_ids
    )
    rules = ("rbi2026.reporting_channels", "rbi2026.bank_first_response")
    if shared_code:
        rules += (
            "rbi2026.customer_negligence",
            "rbi2026.customer_negligence_liability",
            "rbi2026.zero_liability_bank_negligence",
        )
        detail = (
            f"Report {when}. The rules count giving someone a code, PIN or password as "
            "negligence: then, unless the bank was also at fault, the loss up to your report is "
            "yours"
            + (", apart from what the compensation scheme covers" if compensation else "")
            + ", and any loss after you report is the bank's."
        )
    elif facts.how_money_left is MoneyLeft.PAID_UNDER_THREAT:
        rules += _THREAT_RULES
        detail = f"Report {when}. {_UNDER_THREAT}"
    elif window is not None:
        rules += ("rbi2026.burden_of_proof",)
        of = "the first payment" if facts.over_several_days else "the fraud"
        detail = f"Report {when}. " + _if_made_without_you(
            facts,
            f"reporting within 5 calendar days of {of} gets you the full amount back, unless the "
            "bank proves you were negligent.",
        )
    elif later_only:
        rules += ("rbi2026.burden_of_proof", "rbi2026.zero_liability_bank_negligence")
        detail = (
            "Report today. Your first payment is more than 5 days old, but the 5 days count from "
            "each payment, so later ones may still be inside theirs. "
            + _if_made_without_you(
                facts,
                "each payment you report within 5 calendar days of it comes back in full, unless "
                "the bank proves you were negligent. For the older ones, you still get the money "
                "back if the bank was at fault; otherwise the bank's policy decides.",
            )
        )
    else:
        rules += ("rbi2026.zero_liability_bank_negligence",)
        detail = (
            "Report now. The 5-day window has passed: if the bank was at fault, you still get the "
            "full amount back; otherwise how much comes back depends on the bank's policy. Once "
            "you report, the bank must stop further transactions, and any loss after that is "
            "borne by the bank."
        )
    if compensation:
        detail += " It is also a condition for compensation if the bank finds you negligent."
    return Action(
        kind=kind,
        status=ActionStatus.TODO,
        title=title,
        detail=f"{_HOW_TO_REACH_BANK} {detail}",
        due=window.due if window is not None else None,
        latest_possible=window.latest_possible if window is not None else None,
        rule_ids=(deadline.rule_ids if deadline is not None else ()) + rules,
    )


def _if_made_without_you(facts: CaseFacts, outcome: str) -> str:
    """`outcome`, with its condition spelled out while we don't know how the money left.

    "If it wasn't your fault, you get the full amount back" was too loose: a victim who paid
    under threat believes it wasn't their fault, and the zero liability isn't for them.
    """
    if facts.how_money_left is MoneyLeft.TAKEN_WITHOUT_VICTIM:
        return outcome[0].upper() + outcome[1:]
    payment = "payments" if facts.over_several_days else "payment"
    return (
        f"If someone else made the {payment} without you, and you gave no one a code, PIN or "
        f"password: {outcome}"
    )


# A fraud that began before 1 Jan 2027 and went on after it (para 3(2) goes by each payment's date).
_NEWER_RULES_TOO = (
    "Payments from 1 Jan 2027 on fall under RBI's 2026 rules instead, which also have a one-time "
    "compensation scheme for some victims found negligent: ask the bank to apply those rules to "
    "them."
)
_NEWER_RULES_TOO_RULES = ("rbi2026.applicability", "rbi2026.compensation")


# A payment the victim made under threat (a "digital arrest", say), under the 2026 rules: a fraud
# they must handle (4(15A)), but not one the 5-day zero liability covers (76M is for unauthorised
# ones). 76L still applies, and 76O covers anything taken without the victim after reporting.
_UNDER_THREAT = (
    "The rules count a payment you made under threat as a fraud, so the bank must take your "
    "complaint and decide it. Their 5-day zero-liability rule is for payments you didn't "
    "authorise, so it likely doesn't cover this one: the rules promise the full amount back only "
    "if the bank was at fault, and otherwise the bank decides. Any money taken without your "
    "approval after you report is the bank's loss."
)
_THREAT_RULES = (
    "rbi2026.fraudulent_transaction",
    "rbi2026.zero_liability_third_party",
    "rbi2026.zero_liability_bank_negligence",
    "rbi2026.customer_negligence_liability",
)


_NCRP_DETAIL = (
    "Call the National Cyber Crime Helpline on 1930, or file a complaint at cybercrime.gov.in. "
    "Report at the earliest: delay increases the risk of loss."
)


def _report_to_ncrp(facts: CaseFacts, deadline: Deadline | None, today: date) -> Action:
    kind = ActionKind.REPORT_TO_NCRP
    rules: tuple[str, ...] = ("rbi2026.reporting_channels", "rbi2026.bank_first_response")
    if is_older_rules_case(facts) or liability_rules_cover(facts) is False:
        rules = ()  # those rules don't apply here; 1930 is still the official channel
    contacts = ("ncrp_helpline", "ncrp_portal")
    if facts.reported_to_ncrp_on is not None:
        return Action(
            kind=kind,
            status=ActionStatus.DONE,
            title="Reported the fraud on 1930 or cybercrime.gov.in",
            detail=f"Reported on {format_day(facts.reported_to_ncrp_on)}.",
            rule_ids=rules,
            contact_ids=contacts,
        )
    title = "Report the fraud on 1930 or cybercrime.gov.in"
    detail = _NCRP_DETAIL
    if deadline is not None and today <= deadline.latest_possible:
        return Action(
            kind=kind,
            status=ActionStatus.TODO,
            title=title,
            # "Compensation", not "full refund": the model once merged the two conditions.
            detail=(
                f"{detail} To keep the compensation option open (it applies only if the bank "
                f"finds you negligent), report here {_when(deadline, today)}."
            ),
            due=deadline.due,
            latest_possible=deadline.latest_possible,
            rule_ids=rules + deadline.rule_ids,
            contact_ids=contacts,
        )
    if deadline is not None and reporting_window(facts, today) is ReportingWindow.LATER_ONLY:
        return Action(
            kind=kind,
            status=ActionStatus.TODO,
            title=title,
            detail=(
                f"{detail} Your first payment is more than 5 days old, but to keep the "
                "compensation option open for later payments (it applies only if the bank finds "
                "you negligent), report here today."
            ),
            rule_ids=rules + deadline.rule_ids,
            contact_ids=contacts,
        )
    return Action(
        kind=kind,
        status=ActionStatus.TODO,
        title=title,
        detail=detail,
        rule_ids=rules,
        contact_ids=contacts,
    )


def _not_covered(facts: CaseFacts) -> str:
    """Why RBI's liability rules likely don't cover this payment (said plainly, as our reading)."""
    if is_older_rules_case(facts):
        how = (
            "under threat"
            if facts.how_money_left is MoneyLeft.PAID_UNDER_THREAT
            else "after being deceived"
        )
        text = (
            f"You made this payment yourself {how}. The older RBI rules (frauds before 1 Jan "
            "2027) cover only payments you didn't authorise, so they likely don't cover it, and "
            "the bank may not have to refund you."
        )
        if later_payments_under_new_rules(facts) and how == "under threat":
            text += (
                " Payments from 1 Jan 2027 on fall under RBI's 2026 rules instead, which do count "
                "a payment made under threat as a fraud: ask the bank to apply those rules to them."
            )
        return text
    return (
        "You made this payment yourself after being deceived. RBI's rules on who bears a fraud "
        "loss cover payments made without you, with a code tricked out of you, or under threat, "
        "so they likely don't cover it, and the bank may not have to refund you."
    )


def _scope_rules(facts: CaseFacts) -> tuple[str, ...]:
    if is_older_rules_case(facts):
        if (
            later_payments_under_new_rules(facts)
            and facts.how_money_left is MoneyLeft.PAID_UNDER_THREAT
        ):
            return ("rbi2017.scope", "rbi2026.applicability", "rbi2026.fraudulent_transaction")
        return ("rbi2017.scope",)
    return ("rbi2026.fraudulent_transaction", "rbi2026.unauthorised_transaction")


def _complaint_number(facts: CaseFacts) -> Action | None:
    if facts.reported_to_bank_on is None:
        return None  # reporting comes first
    kind = ActionKind.GET_COMPLAINT_NUMBER
    rules = ("rbi2026.acknowledgement", "rbios2026.required_details")
    if facts.bank_complaint_number is not None:
        return Action(
            kind=kind,
            status=ActionStatus.DONE,
            title="Saved your bank complaint number",
            detail=f"Complaint number: {facts.bank_complaint_number}.",
            rule_ids=rules,
        )
    if liability_rules_cover(facts) is False:
        return Action(
            kind=kind,
            status=ActionStatus.TODO,
            title="Get your complaint number from the bank",
            detail=(
                "Ask the bank for a complaint number with the date and time, and keep it safe: "
                "you need it to follow up and to escalate to the RBI Ombudsman."
            ),
            rule_ids=("rbios2026.required_details",),
        )
    return Action(
        kind=kind,
        status=ActionStatus.TODO,
        title="Get your complaint number from the bank",
        detail=(
            "The bank must immediately acknowledge your complaint with a complaint number and the "
            "date and time, by SMS, email or in its app. If you didn't get one, ask for it. Keep "
            "it safe: you need it to follow up and to escalate to the RBI Ombudsman."
        ),
        rule_ids=rules,
    )


def _claim_compensation(facts: CaseFacts, today: date) -> Action | None:
    if not compensation_may_apply(facts) or facts.bank_outcome is BankOutcome.FULL_REFUND:
        return None
    kind = ActionKind.CLAIM_COMPENSATION
    rules = (
        "rbi2026.compensation",
        "rbi2026.compensation_period",
        "rbi2026.customer_negligence_liability",
    )
    if facts.compensation_applied_on is not None:
        return Action(
            kind=kind,
            status=ActionStatus.DONE,
            title="Applied for compensation",
            detail=f"Applied on {format_day(facts.compensation_applied_on)}.",
            rule_ids=rules,
        )
    eligibility = compensation_eligibility(facts, today)
    if eligibility.status == "not_eligible":
        return Action(
            kind=kind,
            status=ActionStatus.MISSED,
            title="Compensation is no longer possible",
            detail="Compensation isn't available: " + "; ".join(eligibility.reasons) + ".",
            rule_ids=rules,
        )
    assert eligibility.estimate_inr is not None
    if eligibility.estimate_inr == COMPENSATION_CAP:
        amount = f"{format_inr(COMPENSATION_CAP)}, the maximum (85% of your net loss is more)"
    else:
        amount = f"about {format_inr(eligibility.estimate_inr)} (85% of your net loss)"
    if eligibility.partial:  # a fraud over several days: some payments may not count
        amount = "at most " + amount.removeprefix("about ") + ", less if only some payments count"
    # Say plainly who has the 5 days: in a live test the model turned "the bank must pay within
    # 5 calendar days of receiving it" into a 5-day deadline for the victim.
    what = (
        f"you can claim one-time compensation of {amount}. Ask the bank for the application "
        "form. Once the bank receives it, the bank has 5 calendar days to pay you."
    )
    if_negligent = "If the bank finds you were negligent (for example, an OTP or PIN was shared)"
    title = "Claim one-time compensation if the bank says you were negligent"
    both_reported = facts.reported_to_bank_on is not None and facts.reported_to_ncrp_on is not None
    if not both_reported:
        return Action(
            kind=kind,
            status=ActionStatus.NOT_YET,
            title=title,
            detail=f"{if_negligent}, {what} First: " + "; ".join(eligibility.reasons) + ".",
            rule_ids=rules,
        )
    note = (" Note: " + "; ".join(eligibility.reasons) + ".") if eligibility.reasons else ""
    if facts.bank_outcome is None:
        # Compensation is only for a negligence case, and only the bank's reply says whether this
        # is one. A "todo" here made the model send a victim who wasn't at fault to ask for the
        # compensation form, as if it replaced the full refund.
        if third_party_zero_liability_may_apply(facts):
            instead = "If the bank doesn't find you negligent, you get the full amount back instead"
            if facts.how_money_left is None:  # "not negligent" alone would fit a threat too
                instead = (
                    "If someone else made the payment without you and the bank doesn't find you "
                    "negligent, you get the full amount back instead"
                )
            zero_rules = _ZERO_LIABILITY_RULES
        else:  # paid under threat, or a code given away: only the bank's fault means a full refund
            instead = "If the bank was at fault, you get the full amount back instead"
            zero_rules = ("rbi2026.zero_liability_bank_negligence",)
        return Action(
            kind=kind,
            status=ActionStatus.NOT_YET,
            title=title,
            detail=(
                f"Only after the bank's reply. {if_negligent} and so doesn't refund you in full, "
                f"{what} {instead} and don't need this.{note}"
            ),
            rule_ids=rules + zero_rules,
        )
    # The bank refunded only part of the loss, or rejected the claim.
    return Action(
        kind=kind,
        status=ActionStatus.TODO,
        title=title,
        detail=(
            f"If the bank didn't refund you in full because it found you negligent, {what}{note}"
        ),
        rule_ids=rules,
    )


# For a victim who wasn't negligent: the bank was at fault (76L), or a third party was and the
# fraud was reported in time (76M). The bank must prove negligence (76K).
_ZERO_LIABILITY_RULES = (
    "rbi2026.zero_liability_bank_negligence",
    "rbi2026.zero_liability_third_party",
    "rbi2026.burden_of_proof",
)


_OUTCOME_TEXT = {
    BankOutcome.FULL_REFUND: " with a full refund",
    BankOutcome.PARTIAL_REFUND: " with a partial refund",
    BankOutcome.REJECTED: ", rejecting your claim",
    None: "",
}


def _bank_resolution(facts: CaseFacts, deadline: Deadline | None, today: date) -> Action | None:
    if deadline is None:
        return None
    kind = ActionKind.BANK_RESOLUTION
    older = is_older_rules_case(facts)
    if older:
        rules = deadline.rule_ids + ("rbi2017.reversal", "rbi2017.burden_of_proof")
        on_rejection = "The bank must prove that you are liable."
        days = f"{resolution_days(facts)} days"
        extra = " It must also credit the disputed amount provisionally within 10 working days."
        if_late = (
            " Under the older rules, a bank that misses this deadline must pay as set out in the "
            "zero- and limited-liability rules."
        )
    else:
        rules = deadline.rule_ids + ("rbi2026.rejection_reasons",)
        on_rejection = "A rejection must give the reason and supporting details."
        days = f"{resolution_days(facts)} calendar days"
        extra = " If it rejects your claim, it must give the reason and supporting details."
        if_late = ""
    if facts.bank_replied_on is not None:
        detail = f"The bank replied on {format_day(facts.bank_replied_on)}"
        detail += _OUTCOME_TEXT[facts.bank_outcome] + "."
        if facts.bank_outcome is BankOutcome.REJECTED:
            detail += " " + on_rejection
        return Action(
            kind=kind,
            status=ActionStatus.DONE,
            title="The bank replied",
            detail=detail,
            rule_ids=rules,
        )
    if today <= deadline.due:
        return Action(
            kind=kind,
            status=ActionStatus.WAITING,
            title="Wait for the bank's decision",
            detail=(
                f"The bank must resolve your complaint by {format_day(deadline.due)} ({days}); "
                f"its own policy may set a shorter time.{extra}"
            ),
            due=deadline.due,
            rule_ids=rules,
        )
    return Action(
        kind=kind,
        status=ActionStatus.OVERDUE,
        title="The bank missed its deadline",
        detail=(
            f"The bank had to resolve your complaint by {format_day(deadline.due)}.{if_late} "
            "You can now escalate to the RBI Ombudsman."
        ),
        due=deadline.due,
        rule_ids=rules,
    )


def _shadow_reversal(facts: CaseFacts, deadline: Deadline | None, today: date) -> Action | None:
    if deadline is None or facts.bank_replied_on is not None:
        return None  # once the bank has decided, the provisional credit no longer matters
    if today <= deadline.due:
        return Action(
            kind=ActionKind.SHADOW_REVERSAL,
            status=ActionStatus.WAITING,
            title="Wait for a provisional credit on your card",
            detail=(
                "For credit card fraud, the bank must give a shadow (provisional) reversal of the "
                f"disputed amount within 5 calendar days, by {format_day(deadline.due)}."
            ),
            due=deadline.due,
            rule_ids=deadline.rule_ids,
        )
    return Action(
        kind=ActionKind.SHADOW_REVERSAL,
        status=ActionStatus.TODO,
        title="Check your card for the provisional credit",
        detail=(
            f"The bank had to give a shadow reversal by {format_day(deadline.due)}. If you can't "
            "see it in your card statement or app, ask the bank about it."
        ),
        due=deadline.due,
        rule_ids=deadline.rule_ids,
    )


def _compensation_payment(
    facts: CaseFacts, deadline: Deadline | None, today: date
) -> Action | None:
    if deadline is None:
        return None
    kind = ActionKind.COMPENSATION_PAYMENT
    if facts.compensation_received_on is not None:
        return Action(
            kind=kind,
            status=ActionStatus.DONE,
            title="Compensation received",
            detail=f"Received on {format_day(facts.compensation_received_on)}.",
            rule_ids=deadline.rule_ids,
        )
    if today <= deadline.due:
        return Action(
            kind=kind,
            status=ActionStatus.WAITING,
            title="Wait for the compensation payment",
            detail=(
                "The bank must pay within 5 calendar days of receiving your application, "
                f"by {format_day(deadline.due)}."
            ),
            due=deadline.due,
            rule_ids=deadline.rule_ids,
        )
    return Action(
        kind=kind,
        status=ActionStatus.OVERDUE,
        title="The compensation payment is late",
        detail=(
            f"The bank had to pay by {format_day(deadline.due)}. Contact the bank about it and "
            "keep a record of what you send and receive."
        ),
        due=deadline.due,
        rule_ids=deadline.rule_ids,
    )


_HOW_TO_FILE_WITH_OMBUDSMAN = (
    "File online at cms.rbi.org.in, by email to crpc@rbi.org.in, or by post. It is free and you "
    "don't need any agent, so never pay anyone to file it. Keep ready: your bank complaint "
    "number, a copy of that complaint, the bank's reply if any, and the transaction details."
)


def _ombudsman(facts: CaseFacts, deadline: Deadline | None, today: date) -> Action | None:
    if deadline is None:
        return None  # not reported to the bank yet, or fully refunded
    assert deadline.opens_on is not None
    common = {
        "kind": ActionKind.ESCALATE_TO_OMBUDSMAN,
        "due": deadline.due,
        "latest_possible": deadline.latest_possible,
        "available_from": deadline.opens_on,
        "rule_ids": deadline.rule_ids
        + (
            "rbios2026.how_to_file",
            "rbios2026.required_details",
            "rbios2026.free_of_cost",
            "rbios2026.police_case_no_bar",
        ),
        "contact_ids": ("rbi_cms_portal", "rbi_crpc_email", "rbi_crpc_post", "rbi_contact_centre"),
    }
    if facts.ombudsman_filed_on is not None:
        return Action(
            **common,
            status=ActionStatus.DONE,
            title="Complained to the RBI Ombudsman",
            detail=(
                f"Filed on {format_day(facts.ombudsman_filed_on)}. Track it at cms.rbi.org.in "
                "with the Ombudsman complaint number and your mobile number."
            ),
        )
    if today < deadline.opens_on:
        return Action(
            **common,
            status=ActionStatus.NOT_YET,
            title="Escalate to the RBI Ombudsman if the bank doesn't resolve it",
            detail=(
                "If the bank rejects your claim or hasn't resolved it in time, you can complain to "
                f"the RBI Ombudsman: from {format_day(deadline.opens_on)}, or as soon as the bank "
                f"replies if you're not satisfied, and by {format_day(deadline.due)}. "
                + _HOW_TO_FILE_WITH_OMBUDSMAN
            ),
        )
    if today <= deadline.latest_possible:
        if facts.bank_outcome in (BankOutcome.PARTIAL_REFUND, BankOutcome.REJECTED):
            reason = "The bank's reply didn't fully resolve your complaint"
        else:
            reason = "The bank's time to resolve your complaint is up"
        return Action(
            **common,
            status=ActionStatus.TODO,
            title="Complain to the RBI Ombudsman",
            detail=(
                f"{reason}, so you can now complain to the RBI Ombudsman. File "
                f"{_when(deadline, today)}. " + _HOW_TO_FILE_WITH_OMBUDSMAN
            ),
        )
    return Action(
        **common,
        status=ActionStatus.MISSED,
        title="The window to complain to the RBI Ombudsman has passed",
        detail=(
            "A complaint must reach the Ombudsman within 90 days, and the last possible day was "
            f"{format_day(deadline.latest_possible)}. Get legal advice about other options."
        ),
    )
