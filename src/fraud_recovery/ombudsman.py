"""The complaint to the RBI Ombudsman, written by code on RBI's own complaint form.

The Reserve Bank - Integrated Ombudsman Scheme, 2026 says a complaint sent by email or post must
be in the format of its Annex, "Form of complaint (to be lodged) with the RBI Ombudsman", and
that every field is mandatory unless marked otherwise. So this letter follows that form, field by
field, with its letters and numbers, and fills in what the case file knows:

- the bank complaint's date and number, the transactions, and the bank's reply, from the facts;
- the brief details: a summary written by code, then the victim's story, checked (story.py);
- the relief: reversal under the liability rules that apply, only where they cover the payment;
- what the app can't know (name, address, the bank's name and branch, the account number, the
  compensation claimed, the consent) as [blanks] for the victim.

Questions (f)(i) and (f)(iv) say "No": the same matter is not before a court or forum, and not
already with the Ombudsman. Only the victim knows, and a "Yes" makes the complaint one the
Ombudsman can't take (clause 10(1)). So the app asks both before the victim approves (commands.py).

When: never too early or too late. The bank must have been approached first, and the complaint
goes in only once the bank's time is up or it has replied with less than a full refund, and
within 90 days after that (clause 10(1)(e) to (g); deadlines.ombudsman_deadline).

Source: the scheme's text from a bank-hosted copy, because RBI's site shows a bot check to
automated fetches. To do: check the form against RBI's own copy (PRODUCTION_CHECKLIST).
"""

from fraud_recovery.case import Case
from fraud_recovery.deadlines import (
    BankOutcome,
    CaseFacts,
    format_day,
    is_older_rules_case,
    later_payments_under_new_rules,
    liability_rules_cover,
    ombudsman_deadline,
    rules_cover,
)
from fraud_recovery.ledger import for_letters, for_pack
from fraud_recovery.letters import (
    CantDraft,
    account_text,
    fraud_summary,
    how_sentence,
    newer_rules_request,
    reported_text,
    the_fraud,
    transaction_lines,
)
from fraud_recovery.rules import load_rule_book

CONTACT_ID = "rbi_crpc_email"
SCHEME = "Reserve Bank - Integrated Ombudsman Scheme, 2026"

# The two questions only the victim can answer, and what a "Yes" means, in their words. A police
# complaint or a criminal case doesn't count as the same matter (clause 10, Explanation 1).
FORM_QUESTIONS = (
    (
        "Is a complaint about this money pending or already decided in a court, consumer forum, "
        "tribunal or arbitration? (A police complaint or FIR doesn't count.)",
        "a complaint about this money is pending or decided in a court, consumer forum, tribunal "
        "or arbitration",
    ),
    (
        "Have you already complained to the RBI Ombudsman about this?",
        "I have already complained to the RBI Ombudsman about it",
    ),
)


def ombudsman_complaint(case: Case, story: str | None) -> tuple[str, str]:
    """The subject and body of the complaint form. Raises CantDraft when it can't go in now."""
    facts = _when_allowed(case)
    known = case.letter_facts
    found = for_letters(case)
    credit_card = bool(known.get("credit_card"))
    number = known.get("bank_complaint_number") or "[the complaint number the bank gave you]"
    replied = facts.bank_replied_on
    reply = f"Yes, dated {format_day(replied)} (a copy is attached)" if replied else "No"
    complainant = [
        "1. Category (Individual, Senior Citizen, Person with Disabilities, or another): "
        "[your category]",
        "2. Name: [your name]",
        "3. Age and gender (optional): [your age and gender, if you want to give them]",
        "4. Mobile number: [your mobile number]",
        "5. Email: [your email address]",
        "6. Full postal address: [your full address, with district, state and PIN code]",
    ]
    against = [
        "Name of the bank: [your bank's name]",
        f"Complaint or acknowledgement number given by the bank: {number}",
        "Branch: [branch name and address, with PIN code]",
    ]
    account = account_text(known, found)
    details = [
        "a) Do you have an account with the bank? Yes",
        f"b) Account or card: {account}",
        f"c) Date of my complaint to the bank: {format_day(facts.reported_to_bank_on)} "
        "(a copy is attached)",
        "d) Transaction details:\n" + "\n".join(transaction_lines(known, False, found)),
        f"e) Did you receive a reply from the bank? {reply}",
        "f) (i) Is the same matter pending or decided in a court, tribunal, arbitration or any "
        "other judicial or quasi-judicial forum? No\n"
        "(ii) Is this complaint made through an advocate? No\n"
        "(iii) If (ii) is Yes, is the advocate the aggrieved person? Not applicable\n"
        "(iv) Has the RBI Ombudsman already dealt with, or is it dealing with, a complaint on the "
        "same grounds? No\n"
        "(v) Am I an employee of the bank, complaining about my employment? No",
        "g) Nature of the complaint: "
        + ("Credit Cards" if credit_card else "Internet/Mobile/Electronic Banking"),
        "h) Brief details of the complaint:\n" + _brief_details(case, facts, story),
        "i) Relief sought:\n" + "\n".join(_relief(facts)),
        "j) Do you claim compensation from the bank? [Yes or No]\n"
        "If yes, the amount and how you worked it out: [amount and calculation]\n"
        "(The Ombudsman can award up to ₹30 lakh for consequential loss, and up to ₹3 lakh for "
        "loss of time, expenses, harassment and mental anguish.)",
    ]
    documents = [
        f"Proof of my complaint to the bank of {format_day(facts.reported_to_bank_on)}: "
        "[a copy of the complaint, or the bank's acknowledgement]",
        *([f"The bank's reply of {format_day(replied)}"] if replied else []),
    ]
    if for_pack(case):  # the payments fit the facts, so the app can make the pack
        documents += [
            "The fraudulent transactions, with my bank's messages and screenshots of them [the "
            "evidence pack: the PDF the app makes when you type /pack]",
            "[other documents, such as bank statements]",
        ]
    else:
        documents.append("[other documents, such as statements and screenshots]")
    paragraphs = [
        "To: The RBI Ombudsman, Centralised Receipt and Processing Centre, Reserve Bank of "
        "India, Chandigarh",
        f"Complaint to the RBI Ombudsman under the {SCHEME}",
        "Consent: I hereby provide my free, specific and informed consent to Reserve Bank of "
        "India for the collection, processing, storage, and use of my personal data for the "
        "purpose of complaint resolution. [Yes or No]",
        "(I) Details of the complainant\n" + "\n".join(complainant),
        "(II) Details of the complaint\n" + "\n".join(against),
        *details,
        "Documents attached:\n" + "\n".join(f"{n}. {d}" for n, d in enumerate(documents, 1)),
        "Declaration: I declare that the information furnished above is true and correct.",
        "Yours faithfully,\n[your name]",
    ]
    subject = f"Complaint to the RBI Ombudsman against [your bank's name]: {fraud_summary(known)}"
    return subject, "\n\n".join(paragraphs)


def _when_allowed(case: Case) -> CaseFacts:
    """The facts, if the Ombudsman can take the complaint today; otherwise CantDraft, why."""
    facts = case.letter_case_facts
    if facts is None:
        raise CantDraft(f"it needs {' and '.join(case.missing())} first")
    if facts.ombudsman_filed_on is not None:
        raise CantDraft(
            f"the victim already complained to the Ombudsman on "
            f"{format_day(facts.ombudsman_filed_on)}; they can track it at cms.rbi.org.in"
        )
    if facts.reported_to_bank_on is None:
        raise CantDraft(
            "the victim must complain to the bank first, and the Ombudsman needs proof of it: "
            "draft the bank complaint, and save reported_to_bank_on once it is sent"
        )
    if facts.bank_replied_on is not None and facts.bank_outcome is None:
        raise CantDraft(
            f"the bank replied on {format_day(facts.bank_replied_on)}: save bank_outcome (what "
            "the reply said) first"
        )
    deadline = ombudsman_deadline(facts)
    if deadline is None:  # reported, so the bank refunded in full
        raise CantDraft("the bank refunded the full amount, so there is nothing to take further")
    assert deadline.opens_on is not None
    if case.today < deadline.opens_on:
        raise CantDraft(
            f"it is too early: the Ombudsman takes the complaint only from "
            f"{format_day(deadline.opens_on)}, or as soon as the bank replies with less than a "
            "full refund. Filed earlier, it would be rejected"
        )
    if case.today > deadline.latest_possible:
        raise CantDraft(
            "it is too late: the complaint had to reach the Ombudsman by "
            f"{format_day(deadline.latest_possible)}"
        )
    return facts


_REPLY = {
    BankOutcome.REJECTED: "rejecting my claim",
    BankOutcome.PARTIAL_REFUND: "refunding only part of the amount",
}


def _brief_details(case: Case, facts: CaseFacts, story: str | None) -> str:
    known = case.letter_facts
    where = "on my card" if known.get("credit_card") else "from my account"
    sentences = [f"I am complaining about {the_fraud(known)}, {where}."]
    if how := how_sentence(known):
        sentences.append(how)
    if reported := reported_text(known):
        sentences.append(reported)
    if facts.bank_replied_on is not None and facts.bank_outcome is not None:
        sentences.append(
            f"The bank replied on {format_day(facts.bank_replied_on)}, "
            f"{_REPLY[facts.bank_outcome]}."
        )
    else:
        sentences.append(
            "The bank has not resolved my complaint, and the time it had to resolve it is over."
        )
    summary = " ".join(sentences)
    return f"{summary}\n{story}" if story else summary


def _relief(facts: CaseFacts) -> list[str]:
    """What the victim asks the Ombudsman for: a reversal only where the rules cover it."""
    if liability_rules_cover(facts) is False:
        relief = [
            "That the bank be directed to examine my complaint and to take the steps it can to "
            "help recover the money."
        ]
    else:
        book = load_rule_book()
        if is_older_rules_case(facts):
            card = book.card("rbi2017.reversal")
            rules = f"the {book.sources[card.source].title}"
        else:
            first = book.card("rbi2026.zero_liability_bank_negligence")
            last = book.card("rbi2026.customer_negligence_liability").paragraph.split(", ")[-1]
            rules = f"the {book.sources[first.source].title} (paras {first.paragraph} to {last})"
        relief = [
            f"That the bank be directed to examine my liability under {rules}, and to reverse "
            "the amount to my account as they provide."
        ]
    if (
        later_payments_under_new_rules(facts)
        and rules_cover(facts.how_money_left, older=False) is not False
    ):
        relief.append(newer_rules_request("That the bank be directed to examine"))
    return relief
