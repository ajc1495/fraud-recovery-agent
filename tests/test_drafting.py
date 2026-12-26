"""The later letters code writes: the RBI Ombudsman form, the reply to the bank and the compensation
application. Each says only what the case file says, and only when it can be sent."""

from datetime import date
from decimal import Decimal

import pytest

from fraud_recovery.case import Case
from fraud_recovery.case_file import render_case_file
from fraud_recovery.confirm import apply_answer
from fraud_recovery.deadlines import BankOutcome, MoneyLeft
from fraud_recovery.drafting import save_letter, stale, write
from fraud_recovery.letters import CantDraft, save_bank_complaint
from fraud_recovery.outbox import DraftKind, OutboxStatus, blanks, without_blanks

OMBUDSMAN = DraftKind.OMBUDSMAN_COMPLAINT
REPLY = DraftKind.REPLY_TO_BANK
COMPENSATION = DraftKind.COMPENSATION_APPLICATION
DIRECTIONS = (
    "RBI (Commercial Banks – Responsible Business Conduct) Third Amendment Directions, 2026"
)
CIRCULAR = (
    "RBI circular on Limiting Liability of Customers in Unauthorised Electronic Banking "
    "Transactions"
)
STORY = "A man called me, said he was from my bank's KYC team, and said my account would close."


def case(today: date = date(2027, 2, 10), how: MoneyLeft | None = None, **known) -> Case:
    """Defrauded of ₹40,000 on 3 Jan 2027, reported on 4 Jan; the rest as given."""
    found = Case(today=today)
    found.record(
        {
            "transaction_date": date(2027, 1, 3),
            "gross_loss_inr": Decimal(40_000),
            "reported_to_bank_on": date(2027, 1, 4),
            **known,
        }
    )
    if how is not None:
        found.answer("how_money_left", how)  # confirmed by the victim
    return found


def rejected(today: date = date(2027, 2, 10), how: MoneyLeft | None = None, **known) -> Case:
    """The same, and the bank rejected the claim on 1 Feb 2027."""
    reply = {"bank_replied_on": date(2027, 2, 1), "bank_outcome": BankOutcome.REJECTED}
    return case(today, how, **{"bank_complaint_number": "HD123456", **reply, **known})


def refused(found: Case, kind: DraftKind, story: str | None = None) -> str:
    with pytest.raises(CantDraft) as error:
        save_letter(found, kind, story)
    assert found.outbox == []
    return str(error.value)


def body(found: Case, kind: DraftKind, story: str | None = None) -> str:
    return write(found, kind, story)[1]


# ------------------------------------------------------------------ when the Ombudsman can be asked


def test_the_ombudsman_needs_the_bank_first_and_the_facts():
    assert refused(Case(today=date(2027, 2, 10)), OMBUDSMAN) == (
        "it needs transaction_date and gross_loss_inr first"
    )
    early = Case(today=date(2027, 2, 10))
    early.record({"transaction_date": date(2027, 1, 3), "gross_loss_inr": Decimal(40_000)})
    assert refused(early, OMBUDSMAN).startswith("the victim must complain to the bank first")


def test_the_ombudsman_waits_for_the_banks_time_and_then_has_90_days():
    # Reported on 4 Jan 2027: the bank has 45 calendar days, to 18 Feb, so the Ombudsman takes
    # it from 19 Feb, and must have it by 19 May 2027 (90 days after the bank's time).
    assert refused(case(date(2027, 2, 18)), OMBUDSMAN).startswith(
        "it is too early: the Ombudsman takes the complaint only from 19 Feb 2027, or as soon as "
        "the bank replies with less than a full refund. Filed earlier, it would be rejected"
    )
    assert save_letter(case(date(2027, 2, 19)), OMBUDSMAN, None)[0].kind is OMBUDSMAN
    assert save_letter(case(date(2027, 5, 19)), OMBUDSMAN, None)[0].kind is OMBUDSMAN
    assert refused(case(date(2027, 5, 20)), OMBUDSMAN) == (
        "it is too late: the complaint had to reach the Ombudsman by 19 May 2027"
    )


def test_a_reply_short_of_a_full_refund_opens_the_ombudsman_at_once():
    assert save_letter(rejected(date(2027, 2, 1)), OMBUDSMAN, None)[0].kind is OMBUDSMAN
    replied = case(bank_replied_on=date(2027, 2, 1))
    assert refused(replied, OMBUDSMAN) == (
        "the bank replied on 1 Feb 2027: save bank_outcome (what the reply said) first"
    )
    refunded = case(bank_replied_on=date(2027, 2, 1), bank_outcome=BankOutcome.FULL_REFUND)
    assert refused(refunded, OMBUDSMAN) == (
        "the bank refunded the full amount, so there is nothing to take further"
    )
    filed = rejected(ombudsman_filed_on=date(2027, 2, 5))
    assert refused(filed, OMBUDSMAN) == (
        "the victim already complained to the Ombudsman on 5 Feb 2027; they can track it at "
        "cms.rbi.org.in"
    )


def test_an_unconfirmed_reading_never_opens_the_ombudsman_early():
    # A payment made after a lie: the bank has only 30 days, to 3 Feb, if the victim says so.
    confirmed = case(date(2027, 2, 4), MoneyLeft.PAID_AFTER_DECEPTION)
    assert save_letter(confirmed, OMBUDSMAN, None)[0].kind is OMBUDSMAN
    read = case(date(2027, 2, 4), how_money_left=MoneyLeft.PAID_AFTER_DECEPTION)
    assert "only from 19 Feb 2027" in refused(read, OMBUDSMAN)


# ------------------------------------------------------------------ the Ombudsman form


def test_the_ombudsman_form_is_filled_from_the_case_file():
    found = rejected(how=MoneyLeft.CREDENTIALS_TRICKED, reported_to_ncrp_on=date(2027, 1, 4))
    draft, _ = save_letter(found, OMBUDSMAN, STORY)
    assert draft.to_address == "crpc@rbi.org.in" and draft.story == STORY
    assert draft.subject == (
        "Complaint to the RBI Ombudsman against [your bank's name]: fraudulent transaction of "
        "₹40,000 on 3 Jan 2027"
    )
    text = draft.body
    for line in (
        "Complaint to the RBI Ombudsman under the Reserve Bank - Integrated Ombudsman Scheme, 2026",
        "Complaint or acknowledgement number given by the bank: HD123456",
        "a) Do you have an account with the bank? Yes",
        "b) Account or card: [your account number]",
        "c) Date of my complaint to the bank: 4 Jan 2027 (a copy is attached)",
        "d) Transaction details:\nDate of the fraudulent transaction: 3 Jan 2027\n"
        "Amount lost: ₹40,000\nTransaction reference (UTR): [UTR, from your bank statement or app]",
        "e) Did you receive a reply from the bank? Yes, dated 1 Feb 2027 (a copy is attached)",
        "other judicial or quasi-judicial forum? No\n(ii) Is this complaint made through an "
        "advocate? No\n(iii) If (ii) is Yes, is the advocate the aggrieved person? Not applicable",
        "a complaint on the same grounds? No\n(v) Am I an employee of the bank, complaining "
        "about my employment? No",
        "g) Nature of the complaint: Internet/Mobile/Electronic Banking",
        "h) Brief details of the complaint:\nI am complaining about a fraudulent transaction of "
        "₹40,000 on 3 Jan 2027, from my account. It was made by someone else, using details "
        "obtained from me by fraud. I first reported this fraud to the bank on 4 Jan 2027 "
        "(complaint number HD123456). I also reported it to the national cybercrime helpline "
        "(1930 or cybercrime.gov.in) on 4 Jan 2027. The bank replied on 1 Feb 2027, rejecting "
        f"my claim.\n{STORY}",
        f"i) Relief sought:\nThat the bank be directed to examine my liability under the "
        f"{DIRECTIONS} (paras 76L to 76O), and to reverse the amount to my account as they "
        "provide.",
        "j) Do you claim compensation from the bank? [Yes or No]",
        "Documents attached:\n1. Proof of my complaint to the bank of 4 Jan 2027: [a copy of the "
        "complaint, or the bank's acknowledgement]\n2. The bank's reply of 1 Feb 2027\n3. [other "
        "documents, such as statements and screenshots]",
        "Declaration: I declare that the information furnished above is true and correct.",
    ):
        assert line in text
    assert text.count("[your account number]") == 1
    assert text.endswith("Yours faithfully,\n[your name]")


def test_every_bracket_in_a_letter_is_a_blank_the_victim_sees():
    # Seen here: a 64-character blank in the bank complaint, for several card payments, wasn't
    # read as one, so neither the victim nor the agent was told to fill it in.
    found = rejected(credit_card=True, last_transaction_date=date(2027, 1, 4))
    for kind in (DraftKind.BANK_COMPLAINT, OMBUDSMAN, REPLY):
        subject, text = write(found, kind)
        assert "[" not in without_blanks(subject + text) and "]" not in without_blanks(text)
        assert "[your name]" in blanks(text)


def test_a_card_fraud_and_no_reply_on_the_form():
    text = body(case(date(2027, 2, 19), credit_card=True), OMBUDSMAN)
    assert "b) Account or card: [last 4 digits of your card]" in text
    assert "g) Nature of the complaint: Credit Cards" in text
    assert (
        "I am complaining about a fraudulent transaction of ₹40,000 on 3 Jan 2027, on my card."
        in text
    )
    assert "e) Did you receive a reply from the bank? No" in text
    assert (
        "The bank has not resolved my complaint, and the time it had to resolve it is over." in text
    )
    assert "complaint number" not in text.split("(II)")[1].split("a)")[1]  # none was saved
    assert "\n2. [other documents, such as statements and screenshots]" in text
    assert "It was made by" not in text  # nothing confirmed about how


def test_the_relief_follows_the_rules_that_cover_the_payment():
    deceived = body(rejected(how=MoneyLeft.PAID_AFTER_DECEPTION), OMBUDSMAN)
    assert (
        "i) Relief sought:\nThat the bank be directed to examine my complaint and to take the "
        "steps it can to help recover the money.\n\nj)"
    ) in deceived
    older = Case(today=date(2027, 2, 10))
    older.record({"transaction_date": date(2026, 12, 20), "gross_loss_inr": Decimal(40_000),
                  "last_transaction_date": date(2027, 1, 2),
                  "reported_to_bank_on": date(2027, 1, 2),
                  "bank_replied_on": date(2027, 2, 1),
                  "bank_outcome": BankOutcome.REJECTED})  # fmt: skip
    text = body(older, OMBUDSMAN)
    assert (
        f"That the bank be directed to examine my liability under the {CIRCULAR}, and to reverse "
        "the amount to my account as they provide.\nThat the bank be directed to examine the "
        f"transactions made on or after 1 Jan 2027 under the {DIRECTIONS}, which apply to them "
        "(para 3(2))."
    ) in text
    assert "fraudulent transactions totalling ₹40,000, 20 Dec 2026 to 2 Jan 2027" in text


def across_new_year(how: MoneyLeft) -> Case:
    """Paid from 30 Dec 2026 to 2 Jan 2027, so the older rules apply, and the 2026 rules to the
    later payments; rejected by the bank on 1 Feb 2027."""
    found = Case(today=date(2027, 2, 10))
    found.record({"transaction_date": date(2026, 12, 30), "last_transaction_date": date(2027, 1, 2),
                  "gross_loss_inr": Decimal(9_000), "reported_to_bank_on": date(2027, 1, 2),
                  "bank_replied_on": date(2027, 2, 1), "bank_outcome": BankOutcome.REJECTED,
                  "how_money_left": how})  # fmt: skip
    found.answer("how_money_left", how)
    return found


NEWER = (
    f"the transactions made on or after 1 Jan 2027 under the {DIRECTIONS}, which apply to them "
    "(para 3(2))."
)


def test_across_the_new_year_the_later_payments_get_the_newer_rules_if_they_cover_them():
    # The 2026 rules cover a payment made under threat (para 4(15A)), the older ones don't; neither
    # covers a payment the victim chose to make after a lie. Every letter must agree.
    threat = across_new_year(MoneyLeft.PAID_UNDER_THREAT)
    assert (
        "help recover the money.\nThat the bank be directed to examine " + NEWER + "\n\nj)"
    ) in body(threat, OMBUDSMAN)
    assert (
        "2. Tell me in writing what you have done, and can still do, to help recover the money.\n"
        "3. Examine " + NEWER + "\n\n"
    ) in body(threat, REPLY)
    assert "I made these payments myself, under threat from a third party." in body(threat, REPLY)
    deceived = across_new_year(MoneyLeft.PAID_AFTER_DECEPTION)
    for kind in (OMBUDSMAN, REPLY):
        assert "1 Jan 2027" not in body(deceived, kind)


# ------------------------------------------------------------------ the reply to the bank


def test_a_reply_comes_only_after_a_reply_short_of_a_full_refund():
    assert refused(case(), REPLY) == (
        "a reply to the bank comes only after the bank's reply, and only if it rejected the "
        "claim or refunded part of it: once it has, save bank_replied_on and bank_outcome first"
    )
    refunded = case(bank_replied_on=date(2027, 2, 1), bank_outcome=BankOutcome.FULL_REFUND)
    assert refused(refunded, REPLY) == (
        "the bank refunded the full amount, so there is nothing to dispute"
    )


def test_the_reply_asks_for_reasons_a_review_and_the_money():
    subject, text = write(rejected(how=MoneyLeft.TAKEN_WITHOUT_VICTIM), REPLY, STORY)
    assert subject == (
        "Reply to your decision on my complaint: fraudulent transaction of ₹40,000 on 3 Jan 2027"
    )
    assert (
        "I am writing about my complaint of 4 Jan 2027 (complaint number HD123456) about a "
        "fraudulent transaction of ₹40,000 on 3 Jan 2027. I did not make or authorise this "
        "transaction. Your reply of 1 Feb 2027 rejected my claim, and I do not accept it."
    ) in text
    assert f"My reasons: {STORY}" in text
    assert (
        "Please:\n1. Give me the reasons for your decision and the supporting details (para 76S "
        f"of the {DIRECTIONS}).\n2. Review your decision: the burden of proving that I am liable "
        "lies on the bank (para 76K).\n3. Reverse the amount to my account as the Directions "
        "provide (paras 76L to 76O).\n4. Reply to me in writing."
    ) in text
    assert "If my complaint is not resolved, I may complain to the RBI Ombudsman." in text
    assert "My reasons: [why you disagree with the bank's reply]" in body(rejected(), REPLY)


def test_after_a_partial_refund_the_reply_asks_for_the_rest():
    partial = {"bank_outcome": BankOutcome.PARTIAL_REFUND}
    text = body(rejected(recovered_inr=Decimal(15_000), **partial), REPLY)
    assert "Your reply of 1 Feb 2027 refunded only part of the amount, and I do not" in text
    assert "3. Reverse the remaining ₹25,000 to my account" in text
    assert "3. Reverse the rest of the amount to my account" in body(rejected(**partial), REPLY)


def test_the_reply_under_the_older_rules_and_for_a_payment_the_victim_made():
    older = Case(today=date(2027, 2, 10))
    older.record({"transaction_date": date(2026, 12, 20), "gross_loss_inr": Decimal(9_000),
                  "reported_to_bank_on": date(2026, 12, 21), "bank_replied_on": date(2027, 2, 1),
                  "bank_outcome": BankOutcome.REJECTED})  # fmt: skip
    assert (
        "Please:\n1. Give me the reasons for your decision and the details it relies on.\n2. "
        "Review your decision: the burden of proving customer liability lies on the bank (para "
        f"12 of the {CIRCULAR}).\n3. Reverse the amount to my account as the circular provides."
        "\n4. Reply to me in writing."
    ) in body(older, REPLY)
    deceived = body(rejected(how=MoneyLeft.PAID_AFTER_DECEPTION), REPLY)
    assert (
        "Please:\n1. Give me the reasons for your decision in writing.\n2. Tell me in writing "
        "what you have done, and can still do, to help recover the money.\n\n"
    ) in deceived
    assert "Reverse" not in deceived and "para" not in deceived


# ------------------------------------------------------------------ the compensation application

ELIGIBLE = {
    "reported_to_ncrp_on": date(2027, 1, 4),
    "victim_is_individual": True,
    "compensation_claimed_before": False,
}


def test_the_application_comes_only_after_a_disputed_reply_in_a_case_that_qualifies():
    assert "comes only after the bank's reply" in refused(case(**ELIGIBLE), COMPENSATION)
    older = Case(today=date(2027, 2, 10))
    older.record({"transaction_date": date(2026, 12, 20), "gross_loss_inr": Decimal(9_000)})
    assert refused(older, COMPENSATION) == (
        "the compensation scheme covers only frauds on or after 1 Jan 2027"
    )
    applied = rejected(compensation_applied_on=date(2027, 2, 2), **ELIGIBLE)
    assert refused(applied, COMPENSATION) == "the victim already applied on 2 Feb 2027"
    late = rejected(**{**ELIGIBLE, "reported_to_ncrp_on": date(2027, 1, 10)})
    assert refused(late, COMPENSATION) == (
        "the victim can't claim it: it was reported to cybercrime.gov.in or 1930 after 5 "
        "calendar days"
    )
    assert refused(rejected(reported_to_ncrp_on=date(2027, 1, 4)), COMPENSATION) == (
        "the application states these, so ask the victim and save them first: "
        "victim_is_individual (true for an individual or a sole proprietor); "
        "compensation_claimed_before (false if they never claimed it before)"
    )


def test_the_application_states_the_facts_and_the_amount():
    found = rejected(how=MoneyLeft.CREDENTIALS_TRICKED, gross_loss_inr=Decimal(20_000), **ELIGIBLE)
    subject, text = write(found, COMPENSATION)
    assert subject == (
        "Application for one-time compensation: fraudulent transaction of ₹20,000 on 3 Jan 2027"
    )
    assert (
        f"I am writing under the {DIRECTIONS} to apply for the one-time compensation for a "
        "fraudulent transaction of ₹20,000 on 3 Jan 2027 (para 76T)."
    ) in text
    assert (
        "I also reported it to the national cybercrime helpline (1930 or cybercrime.gov.in) on "
        "4 Jan 2027. Your reply of 1 Feb 2027 to my complaint rejected my claim. I am an "
        "individual (not a company or firm), and I have not claimed this compensation before, "
        "from any bank."
    ) in text
    assert (
        "1. Pay me the compensation of ₹17,000. The scheme pays 85% of the net loss or ₹25,000, "
        "whichever is lower (para 76T), and my net loss is ₹20,000.\n2. If you need this "
        "application on your own form, send me the form at once.\n3. Pay it within 5 calendar "
        "days of receiving my completed application (para 76T)."
    ) in text
    assert "What happened" not in text
    assert f"What happened: {STORY}" in write(found, COMPENSATION, STORY)[1]


def test_an_application_where_some_payments_may_not_count_names_no_amount():
    found = Case(today=date(2027, 7, 20))
    found.record({"transaction_date": date(2027, 6, 20), "last_transaction_date": date(2027, 6, 25),
                  "gross_loss_inr": Decimal(30_000), "reported_to_bank_on": date(2027, 6, 21),
                  "bank_replied_on": date(2027, 7, 15), "bank_outcome": BankOutcome.REJECTED,
                  **{**ELIGIBLE, "reported_to_ncrp_on": date(2027, 6, 21)}})  # fmt: skip
    text = body(found, COMPENSATION)
    assert (
        "1. Pay me the compensation: 85% of my net loss on the payments the scheme covers, or "
        "₹25,000, whichever is lower (para 76T)."
    ) in text


# ------------------------------------------------------------------ drafting and staleness


def test_a_story_that_fails_its_check_drafts_nothing():
    assert refused(rejected(), REPLY, "I paid him myself.") == (
        "the story is too short (at least 20 characters)"
    )
    assert refused(rejected(), REPLY, "I paid him the money myself, as he said.") == (
        "the story says the victim made the payment themselves, and the victim hasn't confirmed "
        "how the money left: leave it out (the letter says it once they confirm it in the app)"
    )
    # Checked before its formatting marks go: here they hide a number that isn't official.
    assert refused(rejected(), REPLY, "He gave me **98765 43210****1930** to call back.") == (
        "the story gives a phone number that isn't an official contact (98765 43210); and it has "
        "numbers that aren't in the case file (98765, 432101930): leave them out, or leave a "
        "[blank] for the victim to fill in"
    )
    assert refused(rejected(), REPLY, "On 9 Jan he called again and took more.").startswith(
        "the story has numbers that aren't in the case file (9)"
    )


def test_the_same_letter_twice_is_one_draft_and_a_new_story_replaces_it():
    found = rejected()
    first, _ = save_letter(found, REPLY, STORY)
    assert save_letter(found, REPLY, f"  *{STORY}*  ") == (first, [])  # the same, once cleaned
    second, replaced = save_letter(found, REPLY, None)
    assert replaced == [first.id] and second.story is None
    with pytest.raises(ValueError, match="no story"):
        save_letter(found, DraftKind.BANK_COMPLAINT, None)


def test_an_approved_letter_is_not_a_waiting_one():
    # Drafting again after approval makes a new draft to approve; the approved one stays as it was,
    # and the case file doesn't call it out of date (it has been sent, or is about to be).
    found = rejected()
    first, _ = save_letter(found, REPLY, STORY)
    found.outbox[0] = first.model_copy(update={"status": OutboxStatus.APPROVED})
    second, replaced = save_letter(found, REPLY, STORY)
    assert second.id != first.id and second.status is OutboxStatus.PROPOSED and replaced == []
    found.record({"recovered_inr": Decimal(5_000)})
    shown = render_case_file(found)
    assert shown.count("(OUT OF DATE: the facts changed") == 1
    assert f"- {first.id} [APPROVED: the victim still has to send it] reply_to_bank" in shown


def test_the_whole_letter_is_checked_too(monkeypatch):
    # Code writes it, so this is a bug if it ever happens: a contact or a secret in a template.
    from fraud_recovery import drafting

    def broken(found, story):
        return "Reply to your decision", "Please call me back on 98765 43210 about this complaint."

    monkeypatch.setitem(drafting.WRITERS, REPLY, broken)
    assert refused(rejected(), REPLY).startswith(
        "the letter gives a phone number that isn't an official contact"
    )


def test_a_draft_goes_out_of_date_when_the_facts_move_on():
    found = rejected()
    draft, _ = save_letter(found, OMBUDSMAN, STORY)
    letter, _ = save_bank_complaint(found)
    assert stale(found, draft) is stale(found, letter) is None
    found.record({"recovered_inr": Decimal(5_000)})
    assert stale(found, draft) == "the facts changed; draft it again with draft_letter"
    assert stale(found, letter) == "the facts changed; draft it again with draft_bank_complaint"
    found.record({"ombudsman_filed_on": date(2027, 2, 9)})
    assert stale(found, draft) == (
        "it can't be sent now: the victim already complained to the Ombudsman on 9 Feb 2027; "
        "they can track it at cms.rbi.org.in"
    )
    assert f"- {draft.id} [WAITING for the victim to approve] ombudsman_complaint" in (
        render_case_file(found)
    )
    assert "(OUT OF DATE: it can't be sent now: the victim already complained" in (
        render_case_file(found)
    )


def test_confirming_the_reading_rewrites_the_waiting_letters_with_their_story():
    found = rejected(how_money_left=MoneyLeft.TAKEN_WITHOUT_VICTIM)
    draft, _ = save_letter(found, REPLY, STORY)
    assert "I did not make" not in draft.body  # not confirmed yet
    answer = apply_answer(found, MoneyLeft.TAKEN_WITHOUT_VICTIM)
    [new] = [d for d in found.outbox if d.status is OutboxStatus.PROPOSED]
    assert answer.rewritten == (new.id,) and answer.withdrawn == ()
    assert new.story == STORY and "I did not make or authorise this transaction." in new.body
    assert found.outbox[0].status is OutboxStatus.SUPERSEDED


def test_correcting_the_reading_withdraws_them_instead():
    found = rejected(how_money_left=MoneyLeft.TAKEN_WITHOUT_VICTIM)
    draft, _ = save_letter(found, REPLY, STORY)
    answer = apply_answer(found, MoneyLeft.CREDENTIALS_TRICKED)
    assert answer.withdrawn == (draft.id,) and answer.rewritten == ()
    assert [d.status for d in found.outbox] == [OutboxStatus.SUPERSEDED]


def test_a_letter_that_cant_be_rewritten_is_left_for_the_case_file_to_flag():
    found = rejected(how_money_left=MoneyLeft.TAKEN_WITHOUT_VICTIM)
    draft, _ = save_letter(found, OMBUDSMAN, None)
    found.record({"ombudsman_filed_on": date(2027, 2, 9)})
    answer = apply_answer(found, MoneyLeft.TAKEN_WITHOUT_VICTIM)
    assert answer.rewritten == () and found.outbox == [draft]


def test_the_longest_letter_fits_a_draft():
    day = date(2027, 1, 4)
    found = rejected(credit_card=True, last_transaction_date=day,
                     recovered_inr=Decimal(5_000), reported_to_ncrp_on=day)  # fmt: skip
    story = "He called me and said my card would be blocked unless I updated my details. " * 10
    story = story[:800].rsplit(" ", 1)[0] + "."
    draft, _ = save_letter(found, OMBUDSMAN, story)
    assert len(draft.story) > 750 and len(draft.body) < 5000


def test_a_reply_for_a_fraud_across_the_new_year_asks_for_the_newer_rules_too():
    older = Case(today=date(2027, 2, 10))
    older.record({"transaction_date": date(2026, 12, 30), "last_transaction_date": date(2027, 1, 2),
                  "gross_loss_inr": Decimal(9_000), "reported_to_bank_on": date(2027, 1, 2),
                  "bank_replied_on": date(2027, 2, 1),
                  "bank_outcome": BankOutcome.REJECTED})  # fmt: skip
    assert (
        "3. Reverse the amount to my account as the circular provides.\n4. Examine the "
        f"transactions made on or after 1 Jan 2027 under the {DIRECTIONS}, which apply to them "
        "(para 3(2)).\n5. Reply to me in writing."
    ) in body(older, REPLY)


def test_the_application_needs_the_1930_report_saved():
    # Within the 5 days, a missing 1930 report isn't yet a reason to refuse: it must be saved.
    found = rejected(date(2027, 1, 6), victim_is_individual=True, compensation_claimed_before=False,
                     bank_replied_on=date(2027, 1, 5))  # fmt: skip
    assert refused(found, COMPENSATION) == (
        "the application states these, so ask the victim and save them first: "
        "reported_to_ncrp_on (the scheme needs a report to 1930 as well)"
    )


def test_the_application_counts_the_net_loss():
    found = rejected(how=MoneyLeft.CREDENTIALS_TRICKED, gross_loss_inr=Decimal(20_000),
                     recovered_inr=Decimal(8_000), bank_outcome=BankOutcome.PARTIAL_REFUND,
                     **ELIGIBLE)  # fmt: skip
    assert (
        "1. Pay me the compensation of ₹10,200. The scheme pays 85% of the net loss or ₹25,000, "
        "whichever is lower (para 76T), and my net loss is ₹12,000."
    ) in body(found, COMPENSATION)
