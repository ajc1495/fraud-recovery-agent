"""The case file: what the model must always know, put in front of it by code on every call.

In live tests the model didn't reliably *pull* what it needed: it skipped `get_action_plan`,
worked out a deadline itself, and once answered with no tools at all. So code *pushes* the case
into every model call instead: the facts saved so far, what is still missing, which rules apply,
and the current plan. The agent loop rebuilds it before each call, so after `record_facts` the
model sees the new plan straight away. Tools remain for saving facts and for extra detail.

Everything here comes from deterministic code (the planner, the rule book, the contact
allowlist); the model only reads it. Status words are instructions to the model, so each status
is spelled out as what it means for the victim.
"""

from datetime import date
from decimal import Decimal
from enum import Enum

from fraud_recovery.case import CONFIRM_FIRST, Case
from fraud_recovery.confirm import FACT
from fraud_recovery.contacts import load_contact_book
from fraud_recovery.deadlines import CaseFacts, MoneyLeft, format_day, rules_cover
from fraud_recovery.drafting import stale
from fraud_recovery.evidence import Status
from fraud_recovery.ledger import letters_problems, too_many
from fraud_recovery.outbox import OutboxStatus
from fraud_recovery.planner import Action, ActionStatus, format_inr, plan_actions, urgent_actions
from fraud_recovery.regime import Regime, crosses_rule_change
from fraud_recovery.rules import load_rule_book

HEADER = (
    "CASE FILE. The system updates this after every tool call; it is the truth about this case. "
    "Use its dates and steps exactly as written."
)

_STATUS = {
    ActionStatus.TODO: "DO NOW",
    ActionStatus.OVERDUE: "OVERDUE: the bank missed its deadline",
    ActionStatus.WAITING: "WAITING for the bank",
    ActionStatus.NOT_YET: "NOT YET: only later, or only if something happens",
    ActionStatus.MISSED: "MISSED: the window has closed",
    ActionStatus.DONE: "DONE",
}


def rules_label(regime: Regime | None) -> str | None:
    match regime:
        case Regime.RBI_2026:
            return "RBI 2026 rules (frauds on or after 1 Jan 2027)"
        case Regime.RBI_2017:
            return "older RBI rules (2017 circular, frauds before 1 Jan 2027)"
    return None


def render_case_file(case: Case) -> str:
    lines = [HEADER, ""]
    if case.known:
        lines.append("Facts saved:")
        for name in CaseFacts.model_fields:  # a fixed order, whatever order they were saved in
            if name in case.known:
                lines.append(f"- {name}: {_show(case.known[name])}{_confirmation(case, name)}")
    else:
        lines.append("Facts saved: none yet.")
    if missing := case.missing():
        lines.append("Still needed before there is a plan: " + ", ".join(missing) + ".")
    if label := rules_label(case.regime):
        if _crosses_rule_change(case):
            label += "; payments from 1 Jan 2027 on fall under the RBI 2026 rules instead"
        lines.append(f"Rules that apply: {label}.")
    lines += _coverage_lines(case)
    lines += _payment_lines(case)
    lines += _outbox_lines(case)

    facts = case.facts
    if facts is None:
        # No dates yet, but some steps are urgent whatever they turn out to be.
        lines += ["", "Plan: none yet. Urgent whatever the dates:"]
        actions = urgent_actions(case.known)
    else:
        try:
            actions = plan_actions(facts, case.today)
        except ValueError as exc:  # the facts are checked on saving, so this shouldn't happen
            lines.append(f"Plan: unavailable ({exc}).")
            return "\n".join(lines)
        lines += ["", "Plan, most urgent first:"]
    sources: list[str] = []  # rule ids, in order of first use
    for number, action in enumerate(actions, start=1):
        lines += _action_lines(number, action, sources)
    if not sources:
        return "\n".join(lines)
    lines += [
        "",
        "Sources. The victim can't see this list: when you cite a rule, name it in words, like "
        "\"RBI's 2026 Directions, para 76M\". Never cite a paragraph for something it doesn't "
        "say:",
    ]
    rules = load_rule_book()
    for rule_id in sources:
        lines.append(f"- {rules.citation(rule_id)}: {rules.card(rule_id).title}")
    return "\n".join(lines)


def _confirmation(case: Case, name: str) -> str:
    if name not in CONFIRM_FIRST:
        return ""
    if case.confirmed(name):
        return " (confirmed by the victim)"
    return (
        " (your reading of their words; right after your reply the app asks the victim whether it "
        "is true, so don't ask them yourself. No letter says it until they confirm)"
    )


def _coverage_lines(case: Case) -> list[str]:
    how = case.known.get(FACT)
    if how is None and FACT in case.answers:
        return [
            "Not known yet: how_money_left. The victim told the app they aren't sure. Help them "
            "work it out with one simple question, and don't say the bank must refund until it "
            "is known."
        ]
    if how is None:
        return [
            "Not known yet: how_money_left. If the victim's own words already say it (they paid "
            "because of a lie or a threat, gave someone a code, or gave nobody anything), save it "
            "now with record_facts. Otherwise ask, before saying the bank must refund: it decides "
            "whether RBI's liability rules cover this."
        ]
    older = None if case.regime is None else case.regime is Regime.RBI_2017
    if rules_cover(how, older) is False:
        why = "the victim made it themselves"
        later = ""
        if older and how is MoneyLeft.PAID_UNDER_THREAT:
            why += ", and the older rules cover only payments the customer didn't authorise"
            if _crosses_rule_change(case):
                later = (
                    " Payments from 1 Jan 2027 on fall under the RBI 2026 rules, which do count a "
                    "payment made under threat as a fraud: the plan says to ask the bank to apply "
                    "them."
                )
        return [
            f"RBI's liability rules likely don't cover this payment: {why}. {_TELL_ONCE} Never "
            "say the bank must refund it or that compensation applies; reporting fast is what "
            f"still helps.{later}"
        ]
    if how is MoneyLeft.PAID_UNDER_THREAT and older is False:
        return [
            "The victim made this payment under threat: RBI's rules count it as a fraud, but "
            "their 5-day zero-liability rule is for payments the customer didn't authorise, so "
            f"it likely doesn't apply. {_TELL_ONCE} Never say that reporting in time gets them "
            "the full amount back."
        ]
    return []


def _crosses_rule_change(case: Case) -> bool:
    first = case.known.get("transaction_date")
    return first is not None and crosses_rule_change(first, case.known.get("last_transaction_date"))


# Seen live: told only what not to say, the model said nothing, leaving the victim expecting a
# refund. So the case file tells it to say it, once.
_TELL_ONCE = (
    "Tell the victim this once, kindly, as likely rather than certain, in your first reply after "
    "learning it, so they aren't counting on a refund."
)


def _payment_lines(case: Case) -> list[str]:
    """The payments the victim confirmed from their own SMS and screenshots. Only values code
    read and the victim checked: amount, day, rail, the bank's reference. Not the other side's UPI
    ID: it often holds a phone number, which the reply check would refuse to show."""
    lines = []
    counted = [r for r in case.payments if r.status in (Status.FRAUD, Status.BACK)]
    if counted:
        lines.append(
            "Payments the victim checked in the app, from their own SMS and screenshots (the "
            "facts above already include them where the victim chose so):"
        )
    for record in counted:
        payment = record.payment
        if payment.amount is None or payment.on is None:  # pragma: no cover (never counted)
            continue
        what = "taken by the fraud" if record.status is Status.FRAUD else "given back"
        line = f"- {record.id}: {format_inr(payment.amount)} {what} on {format_day(payment.on)}"
        if payment.rail is not None:
            line += f", by {payment.rail}"
        if payment.reference is not None:
            line += f", bank reference {payment.reference}"
        lines.append(line)
    if counted and (problems := letters_problems(case)):
        lines.append(
            "These payments are NOT in the letters, because they disagree with the case's facts: "
            + "; ".join(problems)
            + ". The letters leave the transactions as [blanks] until this is fixed: ask the "
            "victim which is right (a wrong fact is saved again; a wrong payment is checked "
            "again with /review and its id)."
        )
    elif counted and (count := too_many(case)):
        lines.append(
            f"There are {count} of these payments, more than a letter can list: the letters "
            "leave the transactions as [blanks] for the victim to fill in. The evidence pack "
            "lists them all: the victim makes it with /pack."
        )
    elif counted:
        lines.append(
            "The letters list these payments, with their bank references. The victim can make "
            "an evidence pack of them with /pack: a PDF with their bank's messages and "
            "screenshots, to attach to complaints."
        )
    if waiting := sum(r.status is Status.FOUND for r in case.payments):
        lines.append(
            f"Payments read from the victim's messages that they haven't checked yet: {waiting}. "
            "They count only once checked; the victim types /review to do it."
        )
    return lines


_DRAFT_STATUS = {
    OutboxStatus.PROPOSED: "WAITING for the victim to approve",
    OutboxStatus.APPROVED: "APPROVED: the victim still has to send it",
    OutboxStatus.REJECTED: "REJECTED by the victim",
    OutboxStatus.SENT: "SENT by the victim",
}


def _outbox_lines(case: Case) -> list[str]:
    shown = [p for p in case.outbox if p.status is not OutboxStatus.SUPERSEDED]
    if not shown:
        return []
    lines = ["Outbox (drafts the victim approves and sends; you can't send or approve):"]
    for draft in shown:
        to = draft.to_address or "recipient left for the victim"
        line = (
            f"- {draft.id} [{_DRAFT_STATUS[draft.status]}] {draft.kind}, to {to}: {draft.subject}"
        )
        if draft.status is OutboxStatus.PROPOSED and (why := stale(case, draft)):
            line += f" (OUT OF DATE: {why})"
        lines.append(line)
    return lines


def _action_lines(number: int, action: Action, sources: list[str]) -> list[str]:
    head = f"{number}. [{_STATUS[action.status]}] {action.title}"
    when = []
    if action.available_from is not None:
        when.append(f"from {format_day(action.available_from)}")
    if action.due is not None:
        when.append(f"due {format_day(action.due)}")
    if when:
        head += f" ({', '.join(when)})"
    lines = [head, f"   {action.detail}"]
    if action.status is ActionStatus.DONE:
        return lines
    book = load_contact_book()
    for contact_id in action.contact_ids:
        contact = book.contact(contact_id)
        lines.append(f"   Contact: {contact.name}: {contact.value} ({contact.purpose})")
    # By paragraph, not by number: live, the model copied "[1]" into replies, where it means
    # nothing to the victim.
    refs = []
    for rule_id in action.rule_ids:
        if rule_id not in sources:
            sources.append(rule_id)
        refs.append(load_rule_book().part(rule_id))
    if refs:
        lines.append(f"   Sources: {'; '.join(dict.fromkeys(refs))}")
    return lines


def _show(value: object) -> str:
    match value:
        case bool():
            return "yes" if value else "no"
        case date():
            return f"{value.isoformat()} ({format_day(value)})"
        case Decimal():
            return format_inr(value)
        case Enum():
            return str(value.value)
    return str(value)
