"""The two later letters to the bank, written by code: the reply to its decision, and the
application for RBI's one-time compensation.

Same approach as the first complaint (letters.py): facts from the case file, rules from the rule
cards, [blanks] for what the app doesn't know, and the victim's own words only in a checked story
(story.py). Each letter also has a time when it makes sense, and code refuses it before then,
with the reason. In a live test the model sent a victim who wasn't at fault to apply for
compensation, as if it replaced the full refund; now that letter can't be written until the
bank's reply leaves a reason for it.
"""

from fraud_recovery.case import Case
from fraud_recovery.deadlines import (
    COMPENSATION_CAP,
    COMPENSATION_SHARE,
    BankOutcome,
    CaseFacts,
    compensation_eligibility,
    compensation_estimate,
    format_day,
    is_older_rules_case,
    later_payments_under_new_rules,
    liability_rules_cover,
    rules_cover,
)
from fraud_recovery.ledger import for_letters
from fraud_recovery.letters import (
    SIGNATURE,
    CantDraft,
    fraud_summary,
    how_sentence,
    newer_rules_request,
    numbered,
    reported_text,
    the_fraud,
    transaction_lines,
)
from fraud_recovery.planner import format_inr
from fraud_recovery.rules import load_rule_book

_DISPUTED = (BankOutcome.REJECTED, BankOutcome.PARTIAL_REFUND)
_REPLY = {
    BankOutcome.REJECTED: "rejected my claim",
    BankOutcome.PARTIAL_REFUND: "refunded only part of the amount",
}


def reply_to_bank(case: Case, story: str | None) -> tuple[str, str]:
    """The victim's answer to a rejection or a partial refund."""
    facts = _after_disputed_reply(case, "a reply to the bank")
    known = case.letter_facts
    found = for_letters(case)
    assert facts.reported_to_bank_on is not None and facts.bank_replied_on is not None
    complaint = f"my complaint of {format_day(facts.reported_to_bank_on)}"
    if number := known.get("bank_complaint_number"):
        complaint += f" (complaint number {number})"
    assert facts.bank_outcome is not None
    intro = f"I am writing about {complaint} about {the_fraud(known)}."
    if how := how_sentence(known):
        intro += f" {how}"
    intro += (
        f" Your reply of {format_day(facts.bank_replied_on)} {_REPLY[facts.bank_outcome]}, and I "
        "do not accept it."
    )
    reasons = story or "[why you disagree with the bank's reply]"
    paragraphs = [
        "To: [your bank's name]",
        "Dear Sir or Madam,",
        intro,
        "\n".join(transaction_lines(known, found=found)),
        f"My reasons: {reasons}",
        "Please:\n" + numbered(_reply_requests(facts)),
        "If my complaint is not resolved, I may complain to the RBI Ombudsman.",
        SIGNATURE,
    ]
    subject = f"Reply to your decision on my complaint: {fraud_summary(known)}"
    return subject, "\n\n".join(paragraphs)


def _reply_requests(facts: CaseFacts) -> list[str]:
    """What the reply asks for. A right to a reversal is claimed only where the rules cover the
    payment; for a payment the victim chose to make after a lie, the bank is asked for help."""
    # A fraud that began before 1 Jan 2027 and went on after it: the later payments fall under
    # the 2026 rules (para 3(2)), which also cover a payment made under threat, as the bank
    # complaint and the Ombudsman complaint say too.
    later = (
        [newer_rules_request()]
        if later_payments_under_new_rules(facts)
        and rules_cover(facts.how_money_left, older=False) is not False
        else []
    )
    if liability_rules_cover(facts) is False:
        return [
            "Give me the reasons for your decision in writing.",
            "Tell me in writing what you have done, and can still do, to help recover the money.",
            *later,
        ]
    book = load_rule_book()

    def para(card_id: str) -> str:
        return book.card(card_id).paragraph

    rest = (
        f"the remaining {format_inr(facts.net_loss_inr)}"
        if facts.recovered_inr
        else "the rest of the amount"
        if facts.bank_outcome is BankOutcome.PARTIAL_REFUND
        else "the amount"
    )
    if is_older_rules_case(facts):
        circular = book.sources[book.card("rbi2017.burden_of_proof").source].title
        requests = [
            "Give me the reasons for your decision and the details it relies on.",
            "Review your decision: the burden of proving customer liability lies on the bank "
            f"(para {para('rbi2017.burden_of_proof')} of the {circular}).",
            f"Reverse {rest} to my account as the circular provides.",
        ]
    else:
        directions = book.sources[book.card("rbi2026.burden_of_proof").source].title
        last = para("rbi2026.customer_negligence_liability").split(", ")[-1]
        requests = [
            "Give me the reasons for your decision and the supporting details "
            f"(para {para('rbi2026.rejection_reasons')} of the {directions}).",
            "Review your decision: the burden of proving that I am liable lies on the bank "
            f"(para {para('rbi2026.burden_of_proof')}).",
            f"Reverse {rest} to my account as the Directions provide "
            f"(paras {para('rbi2026.zero_liability_bank_negligence')} to {last}).",
        ]
    return [*requests, *later, "Reply to me in writing."]


def compensation_application(case: Case, story: str | None) -> tuple[str, str]:
    """The application for RBI's one-time compensation (2026 rules, para 76T)."""
    older = case.letter_case_facts
    if older is not None and is_older_rules_case(older):
        raise CantDraft("the compensation scheme covers only frauds on or after 1 Jan 2027")
    facts = _after_disputed_reply(case, "the compensation application")
    if facts.compensation_applied_on is not None:
        raise CantDraft(
            f"the victim already applied on {format_day(facts.compensation_applied_on)}"
        )
    eligibility = compensation_eligibility(facts, case.today)
    if eligibility.status == "not_eligible":
        raise CantDraft("the victim can't claim it: " + "; ".join(eligibility.reasons))
    # The letter declares these, so each must be a saved fact, not a guess.
    needed = []
    if facts.victim_is_individual is not True:
        needed.append("victim_is_individual (true for an individual or a sole proprietor)")
    if facts.compensation_claimed_before is not False:
        needed.append("compensation_claimed_before (false if they never claimed it before)")
    if facts.reported_to_ncrp_on is None:
        needed.append("reported_to_ncrp_on (the scheme needs a report to 1930 as well)")
    if needed:
        raise CantDraft(
            "the application states these, so ask the victim and save them first: "
            + "; ".join(needed)
        )
    known = case.letter_facts
    book = load_rule_book()
    card = book.card("rbi2026.compensation")
    title = book.sources[card.source].title
    assert facts.bank_replied_on is not None and facts.bank_outcome is not None
    share = f"{COMPENSATION_SHARE * 100:.0f}%"
    cap = format_inr(COMPENSATION_CAP)
    if eligibility.partial:  # some payments may not count, so no amount
        amount = (
            f"Pay me the compensation: {share} of my net loss on the payments the scheme covers, "
            f"or {cap}, whichever is lower (para {card.paragraph})."
        )
    else:
        amount = (
            f"Pay me the compensation of {format_inr(compensation_estimate(facts))}. The scheme "
            f"pays {share} of the net loss or {cap}, whichever is lower (para {card.paragraph}), "
            f"and my net loss is {format_inr(facts.net_loss_inr)}."
        )
    facts_part = [
        f"Your reply of {format_day(facts.bank_replied_on)} to my complaint "
        f"{_REPLY[facts.bank_outcome]}.",
        "I am an individual (not a company or firm), and I have not claimed this compensation "
        "before, from any bank.",
    ]
    paragraphs = [
        "To: [your bank's name]",
        "Dear Sir or Madam,",
        f"I am writing under the {title} to apply for the one-time compensation for "
        f"{the_fraud(known)} (para {card.paragraph}).",
        "\n".join(transaction_lines(known, found=for_letters(case))),
        f"{reported_text(known)} {' '.join(facts_part)}",
        *([f"What happened: {story}"] if story else []),
        "Please:\n"
        + numbered(
            [
                amount,
                "If you need this application on your own form, send me the form at once.",
                "Pay it within 5 calendar days of receiving my completed application "
                f"(para {card.paragraph}).",
            ]
        ),
        SIGNATURE,
    ]
    subject = f"Application for one-time compensation: {fraud_summary(known)}"
    return subject, "\n\n".join(paragraphs)


def _after_disputed_reply(case: Case, what: str) -> CaseFacts:
    """The facts, if the bank has replied with less than a full refund; otherwise CantDraft."""
    facts = case.letter_case_facts
    if facts is None:
        raise CantDraft(f"it needs {' and '.join(case.missing())} first")
    if facts.bank_outcome is BankOutcome.FULL_REFUND:
        raise CantDraft("the bank refunded the full amount, so there is nothing to dispute")
    if facts.bank_outcome not in _DISPUTED:
        raise CantDraft(
            f"{what} comes only after the bank's reply, and only if it rejected the claim or "
            "refunded part of it: once it has, save bank_replied_on and bank_outcome first"
        )
    return facts
