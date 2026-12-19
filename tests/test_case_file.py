"""The case file: the facts and the plan that code puts in front of the model on every call."""

import re
from datetime import date
from decimal import Decimal

from fraud_recovery.case import Case
from fraud_recovery.case_file import render_case_file
from fraud_recovery.contacts import load_contact_book
from fraud_recovery.deadlines import MoneyLeft
from fraud_recovery.letters import bank_complaint, save_bank_complaint
from fraud_recovery.outbox import DraftKind, OutboxStatus, Proposal
from fraud_recovery.rules import load_rule_book

TODAY = date(2027, 1, 4)
FRAUD = date(2027, 1, 3)  # report by 7 Jan 2027 (8 Jan only on the looser reading)


def story_case(**more) -> Case:
    known = {"transaction_date": FRAUD, "gross_loss_inr": Decimal(40_000)} | more
    return Case(today=TODAY, known=known)


def test_a_new_case_has_no_plan_and_says_what_is_missing():
    text = render_case_file(Case(today=TODAY))
    assert "Facts saved: none yet." in text
    assert "Still needed before there is a plan: transaction_date, gross_loss_inr." in text
    assert "Plan: none yet." in text


def test_partial_facts_are_shown_without_a_plan():
    text = render_case_file(Case(today=TODAY, known={"transaction_date": FRAUD}))
    assert "- transaction_date: 2027-01-03 (3 Jan 2027)" in text
    assert "Still needed before there is a plan: gross_loss_inr." in text
    assert "Rules that apply: RBI 2026 rules" in text
    assert "Plan: none yet." in text


def test_the_plan_spells_out_what_each_status_means():
    text = render_case_file(story_case())
    assert "1. [DO NOW] Report the fraud to your bank" in text
    assert "(due 7 Jan 2027)" in text
    # Seen live: the model computed "by 8 Jan" itself. The looser date is never offered.
    assert "8 Jan 2027" not in text
    # Seen live: a "todo" compensation step was read as "ask for the form now".
    assert "[NOT YET: only later, or only if something happens] Claim one-time compensation" in (
        text
    )


def test_contacts_come_from_the_allowlist():
    text = render_case_file(story_case())
    book = load_contact_book()
    for line in text.splitlines():
        if line.strip().startswith("Contact:"):
            name_and_value = line.strip().removeprefix("Contact: ").split(" (")[0]
            assert any(name_and_value == f"{c.name}: {c.value}" for c in book.contacts.values()), (
                line
            )


def test_every_source_reference_is_listed_with_its_real_citation():
    text = render_case_file(story_case())
    listed = re.findall(r"^- (.+)$", text.split("\nSources. ")[1], flags=re.MULTILINE)
    rules = load_rule_book()
    cited = {f"{rules.citation(c.id)}: {c.title}": rules.part(c.id) for c in rules.cards.values()}
    assert set(listed) <= set(cited) and len(listed) == len(set(listed))
    used = {part for line in re.findall(r"   Sources: (.*)", text) for part in line.split("; ")}
    assert used == {cited[line] for line in listed}
    # The title says what each paragraph is about (76U was cited for the 5-day payment, twice).
    assert any("76U: How long the compensation scheme runs" in v for v in listed)
    # Seen live: the model copied source numbers ("[1]") into replies.
    assert not re.search(r"\[\d+\]", text)


def test_a_step_names_each_paragraph_once():
    """Several rule cards can come from one paragraph: the Ombudsman step uses three from Q17."""
    case = Case(today=date(2027, 2, 10))
    case.record(
        {
            "transaction_date": "2026-11-10",
            "gross_loss_inr": 25000,
            "reported_to_bank_on": "2026-11-10",
            "bank_replied_on": "2027-01-20",
            "bank_outcome": "rejected",
        }
    )
    lines = re.findall(r"   Sources: (.*)", render_case_file(case))
    assert any("; Q17; " in line for line in lines)
    for line in lines:
        parts = line.split("; ")
        assert len(parts) == len(set(parts)), line


def test_done_steps_are_short_and_facts_keep_a_fixed_order():
    case = story_case(
        reported_to_ncrp_on=TODAY,
        bank_complaint_number="CMP12345",
        reported_to_bank_on=TODAY,
        victim_is_individual=True,
    )
    text = render_case_file(case)
    names = re.findall(r"^- (\w+):", text, flags=re.MULTILINE)
    assert names == [
        "transaction_date",
        "gross_loss_inr",
        "victim_is_individual",
        "reported_to_bank_on",
        "bank_complaint_number",
        "reported_to_ncrp_on",
    ]
    assert "- victim_is_individual: yes" in text
    done = text.split("[DONE] Reported the fraud to your bank")[1].split("\n")
    assert done[1].strip() == "Reported on 4 Jan 2027."
    assert not done[2].strip().startswith(("Contact:", "Sources:"))


def test_older_rules_cases_get_a_plan_too():
    case = Case(today=date(2026, 12, 21), known={"transaction_date": date(2026, 12, 20)})
    case.record({"gross_loss_inr": 15_000})
    text = render_case_file(case)
    assert "Rules that apply: older RBI rules" in text
    assert "Plan, most urgent first:" in text


# ------------------------------------------------------------------------------- the outbox


def draft(id: str, status: OutboxStatus, kind=DraftKind.BANK_COMPLAINT, to=None) -> Proposal:
    body = "I was defrauded of Rs 40,000 on 3 Jan 2027."
    return Proposal(id=id, kind=kind, to_contact_id=to, subject=f"Draft {id}", body=body,
                    status=status)  # fmt: skip


def test_the_outbox_shows_each_drafts_status_but_not_replaced_ones():
    case = story_case()
    case.outbox += [
        draft("aaaaaa", OutboxStatus.SUPERSEDED),
        draft("bbbbbb", OutboxStatus.APPROVED),
        draft("cccccc", OutboxStatus.PROPOSED, DraftKind.OMBUDSMAN_COMPLAINT, "rbi_crpc_email"),
    ]
    text = render_case_file(case)
    assert "Outbox (drafts the victim approves and sends; you can't send or approve):" in text
    assert "aaaaaa" not in text
    assert (
        "- bbbbbb [APPROVED: the victim still has to send it] bank_complaint, "
        "to recipient left for the victim: Draft bbbbbb"
    ) in text
    assert (
        "- cccccc [WAITING for the victim to approve] ombudsman_complaint, "
        "to crpc@rbi.org.in: Draft cccccc"
    ) in text


def test_no_outbox_section_without_drafts():
    assert "Outbox" not in render_case_file(story_case())
    case = story_case()
    case.outbox.append(draft("aaaaaa", OutboxStatus.SUPERSEDED))
    assert "Outbox" not in render_case_file(case)


def test_before_there_is_a_plan_the_urgent_steps_are_still_there():
    # Seen live: with no date, the case file had nothing for the model to tell the victim.
    text = render_case_file(Case(today=TODAY, known={"gross_loss_inr": Decimal(48765)}))
    assert "Plan: none yet. Urgent whatever the dates:" in text
    assert (
        "1. [DO NOW] Report the fraud to your bank and block your card, UPI and net banking" in text
    )
    assert "2. [DO NOW] Report the fraud on 1930 or cybercrime.gov.in" in text
    assert "Contact: National Cyber Crime Helpline: 1930" in text
    assert "Sources" not in text  # which rules apply isn't known yet


def test_a_pending_bank_letter_is_flagged_when_the_facts_change():
    case = Case(today=TODAY, known={"gross_loss_inr": Decimal(40_000)})
    subject, body = bank_complaint(case.known)
    case.outbox.append(Proposal(id="aaaaaa", kind=DraftKind.BANK_COMPLAINT, to_contact_id=None,
                                subject=subject, body=body))  # fmt: skip
    assert "OUT OF DATE" not in render_case_file(case)
    case.record({"transaction_date": "2027-01-03"})
    assert "aaaaaa [WAITING for the victim to approve] bank_complaint" in render_case_file(case)
    assert "(OUT OF DATE: the facts changed; draft it again with draft_bank_complaint)" in (
        render_case_file(case)
    )


def test_a_reading_the_victim_has_not_confirmed_is_marked():
    case = story_case(how_money_left=MoneyLeft.PAID_UNDER_THREAT)
    line = "- how_money_left: paid_under_threat"
    text = render_case_file(case)
    assert f"{line} (your reading of their words; right after your reply the app asks" in text
    assert "so don't ask them yourself" in text
    assert text.count("your reading of their words") == 1  # only this fact is marked
    case.answer("how_money_left", MoneyLeft.PAID_UNDER_THREAT)
    assert f"{line} (confirmed by the victim)\n" in render_case_file(case)
    assert render_case_file(case).count("confirmed by the victim") == 1  # only this fact is marked


def test_not_sure_is_shown_so_the_agent_can_help():
    case = story_case()
    assert "aren't sure" not in render_case_file(case)
    case.answer("how_money_left", None)
    text = render_case_file(case)
    assert "Not known yet: how_money_left. The victim told the app they aren't sure." in text
    assert "don't say the bank must refund until it is known" in text


def test_an_unconfirmed_reading_does_not_make_the_letter_out_of_date():
    # The agent can't fix that by drafting again: the app updates the letter with the answer.
    case = story_case()
    save_bank_complaint(case)
    case.record({"how_money_left": "paid_under_threat"})
    assert "OUT OF DATE" not in render_case_file(case)
    case.answer("how_money_left", MoneyLeft.PAID_UNDER_THREAT)
    assert "OUT OF DATE" in render_case_file(case)
