"""How the money left: the model only suggests it, and the victim's answer has the last word."""

from datetime import date
from decimal import Decimal

import pytest

from fraud_recovery.case import Case
from fraud_recovery.confirm import (
    FACT,
    STATEMENTS,
    Answer,
    apply_answer,
    follow_up,
    letter_is_current,
    needs_answer,
)
from fraud_recovery.deadlines import MoneyLeft
from fraud_recovery.letters import bank_complaint, how_sentence, save_bank_complaint
from fraud_recovery.outbox import Draft, DraftKind, OutboxStatus, propose

TRICKED, THREAT = MoneyLeft.CREDENTIALS_TRICKED, MoneyLeft.PAID_UNDER_THREAT


def new_case(how: MoneyLeft | None = None) -> Case:
    case = Case(today=date(2027, 1, 4))
    case.record({"transaction_date": "2027-01-03", "gross_loss_inr": 15000})
    if how is not None:
        case.record({FACT: how.value})
    return case


def waiting(case: Case) -> list:
    return [draft for draft in case.outbox if draft.status is OutboxStatus.PROPOSED]


def reply_to_bank(case: Case) -> str:
    draft = Draft(kind=DraftKind.REPLY_TO_BANK, subject="My case", body="I paid this money myself.")
    return propose(case.outbox, draft)[0].id


# ------------------------------------------------------------------------- when the app asks


def test_a_reading_is_asked_about_until_the_victim_confirms_it():
    case = new_case()
    assert not needs_answer(case)  # nothing saved: finding out is the agent's job
    case.record({FACT: "credentials_tricked"})
    assert needs_answer(case) and not case.confirmed(FACT)
    apply_answer(case, TRICKED)
    assert not needs_answer(case) and case.confirmed(FACT)
    assert not needs_answer(case, for_letter=True)


def test_before_the_letter_is_approved_it_is_asked_even_with_nothing_saved():
    case = new_case()
    assert needs_answer(case, for_letter=True)
    apply_answer(case, None)  # "I'm not sure" is an answer too
    assert not needs_answer(case, for_letter=True)


def test_a_reading_the_model_changes_later_is_asked_about_again():
    case = new_case(TRICKED)
    apply_answer(case, TRICKED)
    case.record({FACT: "credentials_tricked"})  # the same again: nothing new to ask
    assert not needs_answer(case)
    case.record({FACT: "paid_under_threat"})
    assert needs_answer(case) and FACT not in case.letter_facts


def test_a_reading_after_not_sure_is_asked_about():
    case = new_case()
    apply_answer(case, None)
    case.record({FACT: "paid_under_threat"})
    assert needs_answer(case)


def test_a_fact_taken_back_takes_the_answer_with_it():
    case = new_case(TRICKED)
    apply_answer(case, TRICKED)
    case.record({"forget": [FACT]})
    assert case.answers == {}
    case.record({FACT: "credentials_tricked"})
    assert needs_answer(case)


def test_forgetting_a_fact_that_isnt_saved_keeps_not_sure():
    case = new_case()
    apply_answer(case, None)
    case.record({"forget": [FACT]})
    assert not needs_answer(case, for_letter=True)  # or the victim is asked the same again


def test_a_refused_save_keeps_the_answer():
    case = new_case(TRICKED)
    apply_answer(case, TRICKED)
    with pytest.raises(ValueError):
        case.record({"forget": [FACT], "reported_to_bank_on": "2026-01-01"})
    assert case.confirmed(FACT)


def test_only_this_fact_is_asked_about():
    with pytest.raises(ValueError, match="gross_loss_inr"):
        new_case().answer("gross_loss_inr", Decimal(1))


# ------------------------------------------------------------------------------- the letter


@pytest.mark.parametrize("how", MoneyLeft)
def test_no_letter_says_how_until_the_victim_confirms(how):
    case = new_case(how)
    sentence = how_sentence(case.known)
    letter, _ = save_bank_complaint(case)
    assert sentence not in letter.body
    assert letter.body == bank_complaint(new_case().known)[1]
    answer = apply_answer(case, how)
    assert waiting(case) == [answer.letter]
    assert sentence in answer.letter.body
    assert (answer.letter.subject, answer.letter.body) == bank_complaint(case.known)


def test_a_correction_puts_the_victims_words_in_the_letter():
    case = new_case(THREAT)
    save_bank_complaint(case)
    answer = apply_answer(case, TRICKED)
    assert case.known[FACT] is TRICKED
    assert answer.changed and answer.suggested is THREAT
    assert "under threat" not in answer.letter.body
    assert "using details obtained from me by fraud" in answer.letter.body


def test_not_sure_removes_the_reading_and_the_letter_leaves_it_out():
    case = new_case(THREAT)
    letter, _ = save_bank_complaint(case)
    answer = apply_answer(case, None)
    assert FACT not in case.known and case.answers == {FACT: None}
    assert answer.letter is None and waiting(case) == [letter]  # it never said so
    assert "myself" not in letter.body


def test_a_confirmed_letter_goes_back_when_the_answer_becomes_not_sure():
    case = new_case(THREAT)
    apply_answer(case, THREAT)
    save_bank_complaint(case)
    case.record({FACT: "credentials_tricked"})
    answer = apply_answer(case, None)
    assert "threat" not in answer.letter.body


def test_without_a_letter_waiting_none_is_written():
    case = new_case(TRICKED)
    assert letter_is_current(case)
    assert apply_answer(case, TRICKED).letter is None and case.outbox == []


def test_a_letter_already_approved_is_never_touched():
    case = new_case(THREAT)
    letter, _ = save_bank_complaint(case)
    case.outbox[0] = letter.model_copy(update={"status": OutboxStatus.APPROVED})
    before = list(case.outbox)
    assert apply_answer(case, TRICKED).letter is None
    assert case.outbox == before


def test_a_letter_that_lacks_a_saved_fact_is_not_current():
    case = new_case()
    save_bank_complaint(case)
    assert letter_is_current(case)
    case.record({FACT: "credentials_tricked"})
    assert letter_is_current(case)  # a reading isn't in a letter yet
    case.record({"last_transaction_date": "2027-01-04"})
    assert not letter_is_current(case)


# ------------------------------------------------------------- messages the model wrote itself


def test_a_correction_withdraws_what_the_model_wrote_on_the_wrong_reading():
    case = new_case(THREAT)
    draft_id = reply_to_bank(case)
    answer = apply_answer(case, TRICKED)
    assert answer.withdrawn == (draft_id,) and waiting(case) == []
    assert "write the other message you drafted for me again" in follow_up(answer)


def test_approved_messages_are_not_withdrawn():
    case = new_case(THREAT)
    reply_to_bank(case)
    case.outbox[0] = case.outbox[0].model_copy(update={"status": OutboxStatus.APPROVED})
    assert apply_answer(case, TRICKED).withdrawn == ()
    assert case.outbox[0].status is OutboxStatus.APPROVED


@pytest.mark.parametrize(("saved", "answer"), [(TRICKED, TRICKED), (None, TRICKED), (None, None)])
def test_nothing_is_withdrawn_when_no_reading_was_wrong(saved, answer):
    case = new_case(saved)
    reply_to_bank(case)
    assert apply_answer(case, answer).withdrawn == ()
    assert len(waiting(case)) == 1


# ------------------------------------------------------------------- what the agent hears


def test_a_plain_yes_costs_no_model_call():
    assert follow_up(Answer(TRICKED, TRICKED)) is None
    assert follow_up(Answer(None, None)) is None


@pytest.mark.parametrize("how", MoneyLeft)
def test_a_change_is_told_to_the_agent_in_the_victims_words(how):
    message = follow_up(Answer(None, how))
    assert message == f"I checked this in the app: {STATEMENTS[how]} What does that mean for me?"
    assert "_" not in message  # no internal names


def test_not_sure_is_told_only_when_it_takes_a_reading_back():
    assert follow_up(Answer(THREAT, None)) == "I'm not sure how the money left my account."


def test_every_way_has_its_own_statement():
    assert set(STATEMENTS) == set(MoneyLeft)
    assert len(set(STATEMENTS.values())) == len(MoneyLeft)
