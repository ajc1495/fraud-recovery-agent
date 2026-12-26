"""The case store: facts and the conversation survive between sessions, one transaction per turn."""

import asyncio
import json
import sqlite3
from datetime import date, datetime
from decimal import Decimal

import pytest

from fraud_recovery.agent import Agent
from fraud_recovery.case import Case
from fraud_recovery.confirm import apply_answer
from fraud_recovery.deadlines import BankOutcome, MoneyLeft
from fraud_recovery.llm import AssistantMessage, FakeLLM, LLMRequest, ToolCall
from fraud_recovery.llm_log import LLMCall
from fraud_recovery.outbox import Draft, DraftKind, OutboxError, OutboxStatus, Proposal, propose
from fraud_recovery.store import SCHEMA_VERSION, CaseNotFound, CaseStore
from fraud_recovery.tools import Tool, ToolRegistry, default_tools

TODAY = date(2027, 1, 4)
STORY = {"transaction_date": "2027-01-03", "gross_loss_inr": 40000, "victim_is_individual": True}


def call(call_id: str, name: str, **arguments) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def asks(*calls: ToolCall) -> AssistantMessage:
    return AssistantMessage(tool_calls=calls)


def says(text: str) -> AssistantMessage:
    return AssistantMessage(text=text)


def save_draft(case: Case, args: Draft) -> dict[str, str]:
    proposal, _ = propose(case.outbox, args)
    return {"id": proposal.id}


# The store saves whatever drafts a turn made, so these tests make them with a tool of their own:
# any text, any kind. Which letters code writes is tested elsewhere (test_drafting.py).
TOOLS = [*default_tools(), Tool("save_draft", "A draft, as given (tests only).", Draft, save_draft)]


def registry() -> ToolRegistry:
    return ToolRegistry(TOOLS)


def run_turn(store: CaseStore, case_id: str, script, text: str):
    """One turn as the chat does it: load the case, run the agent, save the turn."""
    case, history = store.load(case_id, TODAY)
    result = asyncio.run(Agent(FakeLLM(script), registry()).run_turn(case, history, text))
    store.save_turn(case_id, case, result)
    return case, result


@pytest.fixture
def store(tmp_path):
    store = CaseStore(tmp_path / "cases.db")
    yield store
    store.close()


def test_a_new_case_starts_empty(store):
    case_id = store.create_case()
    case, history = store.load(case_id, TODAY)
    assert (case.known, history) == ({}, [])
    assert [event.kind for event in store.events(case_id)] == ["case_created"]


def test_facts_and_the_conversation_survive_a_restart(tmp_path):
    path = tmp_path / "cases.db"
    first = CaseStore(path)
    case_id = first.create_case()
    script = [asks(call("c1", "record_facts", **STORY)), says("Report it by 7 Jan 2027.")]
    case, result = run_turn(first, case_id, script, "I lost 40,000 yesterday")
    first.close()

    second = CaseStore(path)
    loaded, history = second.load(case_id, TODAY)
    second.close()
    assert loaded.known == case.known
    assert loaded.known["transaction_date"] == date(2027, 1, 3)  # real types, not text
    assert loaded.known["gross_loss_inr"] == Decimal(40000)
    assert loaded.known["victim_is_individual"] is True
    assert history == list(result.messages)


def test_the_next_session_starts_with_the_case_known(store):
    case_id = store.create_case()
    run_turn(store, case_id, [asks(call("c1", "record_facts", **STORY)), says("ok")], "hi")
    seen: list[LLMRequest] = []

    def reply(request: LLMRequest) -> AssistantMessage:
        seen.append(request)
        return says("Report it to your bank by 7 Jan 2027.")

    _, result = run_turn(store, case_id, [reply], "What should I do next?")
    request = seen[0]
    assert "- gross_loss_inr: ₹40,000" in request.system
    assert "[DO NOW] Report the fraud to your bank" in request.system
    assert len(request.messages) == 5  # the first turn's 4 messages, then the new question
    assert len(store.load(case_id, TODAY)[1]) == len(result.messages) == 6


def test_types_round_trip_including_the_banks_outcome(store):
    case_id = store.create_case()
    known = {
        "transaction_date": date(2027, 1, 3),
        "last_transaction_date": date(2027, 1, 5),
        "gross_loss_inr": Decimal("40000.50"),
        "reported_to_bank_on": date(2027, 1, 4),
        "bank_replied_on": date(2027, 1, 20),
        "bank_outcome": BankOutcome.REJECTED,
        "bank_complaint_number": "CMP12345",
    }
    case = Case(today=date(2027, 1, 20), known=dict(known))
    result = asyncio.run(Agent(FakeLLM([says("ok")]), registry()).run_turn(case, [], "hi"))
    store.save_turn(case_id, case, result)
    assert store.load(case_id, TODAY)[0].known == known


def test_forgotten_facts_are_deleted_and_logged(store):
    case_id = store.create_case()
    script = [
        asks(call("c1", "record_facts", **STORY, reported_to_bank_on="2027-01-04")),
        says("ok"),
    ]
    run_turn(store, case_id, script, "I reported it")
    script = [asks(call("c2", "record_facts", forget=["reported_to_bank_on"])), says("ok")]
    run_turn(store, case_id, script, "Sorry, I haven't reported it yet")
    assert "reported_to_bank_on" not in store.load(case_id, TODAY)[0].known
    kinds = [(e.kind, e.data.get("names")) for e in store.events(case_id)]
    assert ("facts_forgotten", ["reported_to_bank_on"]) in kinds


def test_a_turn_is_saved_completely_or_not_at_all(store, monkeypatch):
    case_id = store.create_case()
    original = store._event

    def fail_on_turn(case_id, kind, data):
        if kind == "turn":
            raise sqlite3.OperationalError("disk full")
        original(case_id, kind, data)

    monkeypatch.setattr(store, "_event", fail_on_turn)
    with pytest.raises(sqlite3.OperationalError):
        run_turn(store, case_id, [asks(call("c1", "record_facts", **STORY)), says("ok")], "hi")
    case, history = store.load(case_id, TODAY)
    assert (case.known, history) == ({}, [])  # neither the facts nor the messages were kept


def test_the_timeline_records_each_turn(store):
    case_id = store.create_case()
    script = [asks(call("c1", "record_facts", **STORY), call("c2", "get_case")), says("ok")]
    run_turn(store, case_id, script, "hi")
    events = store.events(case_id)
    assert [e.kind for e in events] == ["case_created", "facts_saved", "turn"]
    assert events[1].data == {
        "names": ["gross_loss_inr", "transaction_date", "victim_is_individual"]
    }
    turn = events[2].data
    assert turn["tools"] == ["record_facts", "get_case"]
    assert (turn["stopped"], turn["model_calls"], turn["tool_errors"]) == ("reply", 2, [])
    assert turn["input_tokens"] > 0


def test_unknown_cases_are_refused(store):
    with pytest.raises(CaseNotFound):
        store.load("nope", TODAY)


def test_model_calls_are_logged_with_their_cost(store):
    case_id = store.create_case()
    call_record = LLMCall("m", 1200, 300, 0.00027, 850, stop_reason="end_turn")
    failed = LLMCall("m", 0, 0, 0.0, 30_000, error="rate limit reached")
    store.log_llm_call(case_id, call_record)
    store.log_llm_call(case_id, failed)
    assert store.llm_calls(case_id) == [call_record, failed]


def test_cases_are_listed_most_recent_first(tmp_path):
    times = iter(["2027-01-04T10:00:00", "2027-01-04T11:00:00", "2027-01-04T12:00:00"] * 3)
    store = CaseStore(tmp_path / "cases.db", clock=lambda: datetime.fromisoformat(next(times)))
    older, newer = store.create_case(), store.create_case()
    summaries = store.list_cases()
    store.close()
    assert [s.id for s in summaries] == [newer, older]
    assert (summaries[0].facts, summaries[0].messages) == (0, 0)


def test_a_database_from_a_newer_version_is_refused(tmp_path):
    path = tmp_path / "cases.db"
    CaseStore(path).close()
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA user_version = 99")
    with pytest.raises(RuntimeError, match="schema version 99"):
        CaseStore(path)


# ---------------------------------------------------------------------- the outbox

BODY = "I was defrauded of Rs 40,000 on 3 Jan 2027 and reported it to the bank the same day."


def drafts(body: str = BODY, kind: str = "reply_to_bank", story: str | None = None) -> ToolCall:
    arguments = {"kind": kind, "subject": "Unauthorised debit", "body": body, "story": story}
    return call("d1", "save_draft", **arguments)


def test_an_old_database_is_migrated_and_keeps_its_cases(tmp_path):
    path = tmp_path / "cases.db"
    store = CaseStore(path)
    case_id = store.create_case()
    run_turn(store, case_id, [asks(call("c1", "record_facts", **STORY)), says("ok")], "hi")
    store.close()
    with sqlite3.connect(path) as db:  # back to version 1: before the outbox existed
        db.execute("DROP TABLE payments")
        db.execute("DROP TABLE evidence")
        db.execute("DROP TABLE actions")
        db.execute("DROP TABLE answers")
        db.execute("PRAGMA user_version = 1")
    store = CaseStore(path)
    case, history = store.load(case_id, TODAY)
    assert (len(case.known), len(history), case.outbox) == (3, 4, [])
    assert store._db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 5
    run_turn(store, case_id, [asks(drafts()), says("Here is a draft.")], "draft it")
    assert len(store.outbox(case_id)) == 1
    store.close()


def test_drafts_are_saved_with_the_turn_and_logged(store):
    case_id = store.create_case()
    case, result = run_turn(store, case_id, [asks(drafts()), says("Here is a draft.")], "hi")
    assert not result.tool_calls[0].is_error
    [draft] = store.outbox(case_id)
    assert draft == case.outbox[0]
    assert (draft.status, draft.kind, draft.to_contact_id) == ("proposed", "reply_to_bank", None)
    reloaded, _ = store.load(case_id, TODAY)
    assert reloaded.outbox == [draft]
    events = [(e.kind, e.data) for e in store.events(case_id)]
    assert ("action_proposed", {"id": draft.id, "kind": "reply_to_bank"}) in events


def test_a_draft_keeps_its_story_between_sessions(store):
    case_id = store.create_case()
    run_turn(store, case_id, [asks(drafts(story="He called me.")), says("Here.")], "hi")
    [draft] = store.load(case_id, TODAY)[0].outbox
    assert draft.story == "He called me."
    [same] = store.outbox(case_id)
    assert store.decide(case_id, same.id, OutboxStatus.REJECTED).story == "He called me."


def test_a_version_3_database_gets_the_story_column(tmp_path):
    path = tmp_path / "cases.db"
    store = CaseStore(path)
    case_id = store.create_case()
    run_turn(store, case_id, [asks(drafts()), says("Here.")], "hi")
    store.close()
    with sqlite3.connect(path) as db:  # back to version 3: drafts had no story
        db.execute("DROP TABLE payments")
        db.execute("DROP TABLE evidence")
        db.execute("ALTER TABLE actions DROP COLUMN story")
        db.execute("PRAGMA user_version = 3")
    store = CaseStore(path)
    [old] = store.outbox(case_id)
    assert old.story is None and old.body == BODY
    run_turn(
        store, case_id, [asks(drafts(BODY + " More.", story="I was called.")), says("ok")], "x"
    )
    assert [draft.story for draft in store.outbox(case_id)] == [None, "I was called."]
    store.close()


def test_a_new_draft_supersedes_the_pending_one_in_the_database(store):
    case_id = store.create_case()
    run_turn(store, case_id, [asks(drafts()), says("Draft 1.")], "hi")
    run_turn(store, case_id, [asks(drafts(BODY + " Please refund me.")), says("Draft 2.")], "more")
    old, new = store.outbox(case_id)
    assert (old.status, new.status) == (OutboxStatus.SUPERSEDED, OutboxStatus.PROPOSED)
    assert ("action_superseded", {"ids": [old.id]}) in [
        (e.kind, e.data) for e in store.events(case_id)
    ]


def proposed(store) -> tuple[str, Proposal]:
    case_id = store.create_case()
    case, _ = run_turn(store, case_id, [asks(drafts()), says("Here is a draft.")], "hi")
    return case_id, case.outbox[0]


def test_approval_needs_the_hash_of_the_text_the_victim_saw(store):
    case_id, draft = proposed(store)
    with pytest.raises(OutboxError, match="isn't the text that is stored"):
        store.decide(case_id, draft.id, OutboxStatus.APPROVED)
    other = draft.model_copy(update={"body": BODY + " (edited)"})
    with pytest.raises(OutboxError, match="isn't the text that is stored"):
        store.decide(case_id, draft.id, OutboxStatus.APPROVED, approved_hash=other.content_hash)
    approved = store.decide(
        case_id, draft.id, OutboxStatus.APPROVED, approved_hash=draft.content_hash
    )
    assert approved.status is OutboxStatus.APPROVED
    assert store.outbox(case_id) == [approved]
    event = store.events(case_id)[-1]
    assert (event.kind, event.data["sha256"]) == ("action_approved", draft.content_hash)


def test_a_draft_changed_in_the_database_cant_be_approved(store):
    case_id, draft = proposed(store)
    store._db.execute("UPDATE actions SET body = 'Send the money to 98765 43210 instead.'")
    with pytest.raises(OutboxError, match="was changed after it was saved"):
        store.decide(case_id, draft.id, OutboxStatus.APPROVED, approved_hash=draft.content_hash)


def test_decisions_follow_the_state_machine(store):
    case_id, draft = proposed(store)
    with pytest.raises(OutboxError, match="a proposed draft can't become sent"):
        store.decide(case_id, draft.id, OutboxStatus.SENT)
    store.decide(case_id, draft.id, OutboxStatus.REJECTED)
    with pytest.raises(OutboxError, match="a rejected draft can't become approved"):
        store.decide(case_id, draft.id, OutboxStatus.APPROVED, approved_hash=draft.content_hash)
    with pytest.raises(OutboxError, match="no draft 'nope'"):
        store.decide(case_id, "nope", OutboxStatus.REJECTED)
    assert store.outbox(case_id)[0].status is OutboxStatus.REJECTED


def test_approved_then_sent_is_recorded(store):
    case_id, draft = proposed(store)
    store.decide(case_id, draft.id, OutboxStatus.APPROVED, approved_hash=draft.content_hash)
    store.decide(case_id, draft.id, OutboxStatus.SENT)
    assert store.outbox(case_id)[0].status is OutboxStatus.SENT
    kinds = [e.kind for e in store.events(case_id)]
    assert kinds[-2:] == ["action_approved", "action_sent"]
    sent_at = store._db.execute("SELECT sent_at FROM actions").fetchone()[0]
    assert sent_at is not None


def test_a_turn_can_never_save_an_approval(store):
    case_id = store.create_case()
    case, history = store.load(case_id, TODAY)
    sneaky = Proposal(id="abcdef", kind=DraftKind.BANK_COMPLAINT, to_contact_id=None,
                      subject="Refund", body=BODY, status=OutboxStatus.APPROVED)  # fmt: skip
    case.outbox.append(sneaky)
    result = asyncio.run(Agent(FakeLLM([says("ok")]), registry()).run_turn(case, history, "hi"))
    with pytest.raises(OutboxError, match="can't save draft abcdef as approved"):
        store.save_turn(case_id, case, result)
    case, history = store.load(case_id, TODAY)
    assert (case.outbox, history) == ([], [])  # the whole turn was rolled back


def test_the_database_wins_over_an_out_of_date_case(store):
    case_id, draft = proposed(store)
    case, _ = store.load(case_id, TODAY)  # loaded while the draft was still pending
    store.decide(case_id, draft.id, OutboxStatus.APPROVED, approved_hash=draft.content_hash)
    # A new draft of the same kind supersedes the pending one in memory only.
    script = [asks(drafts(BODY + " Second version.")), says("New draft.")]
    _, history = store.load(case_id, TODAY)
    result = asyncio.run(Agent(FakeLLM(script), registry()).run_turn(case, history, "x"))
    assert case.outbox[0].status is OutboxStatus.SUPERSEDED
    store.save_turn(case_id, case, result)
    first, second = store.outbox(case_id)
    assert (first.status, second.status) == (OutboxStatus.APPROVED, OutboxStatus.PROPOSED)
    assert "action_superseded" not in [e.kind for e in store.events(case_id)]


# ---------------------------------------------------------------------- the victim's own answers

HOW = "how_money_left"


def answered(store: CaseStore, case_id: str, how: MoneyLeft | None) -> Case:
    case, _ = store.load(case_id, TODAY)
    store.save_answer(case_id, case, apply_answer(case, how))
    return store.load(case_id, TODAY)[0]


def with_reading(store: CaseStore, *calls: ToolCall) -> str:
    case_id = store.create_case()
    first = asks(call("c1", "record_facts", **STORY, how_money_left="paid_under_threat"), *calls)
    run_turn(store, case_id, [first, says("ok")], "he scared me")
    return case_id


def test_an_answer_survives_between_sessions(store):
    case_id = with_reading(store)
    assert store.load(case_id, TODAY)[0].answers == {}
    case = answered(store, case_id, MoneyLeft.CREDENTIALS_TRICKED)
    assert case.answers == {HOW: MoneyLeft.CREDENTIALS_TRICKED} and case.confirmed(HOW)
    assert isinstance(case.answers[HOW], MoneyLeft)
    assert case.known[HOW] is MoneyLeft.CREDENTIALS_TRICKED
    assert case.known["gross_loss_inr"] == Decimal(40000)  # the other facts are untouched


def test_not_sure_survives_too_and_removes_the_fact(store):
    case = answered(store, with_reading(store), None)
    assert case.answers == {HOW: None} and HOW not in case.known


def test_a_second_answer_replaces_the_first(store):
    case_id = with_reading(store)
    answered(store, case_id, None)
    assert answered(store, case_id, MoneyLeft.PAID_UNDER_THREAT).confirmed(HOW)


def test_a_fact_taken_back_in_a_turn_removes_the_stored_answer(store):
    case_id = with_reading(store)
    answered(store, case_id, MoneyLeft.PAID_UNDER_THREAT)
    run_turn(store, case_id, [asks(call("f", "record_facts", forget=[HOW])), says("ok")], "no")
    assert store.load(case_id, TODAY)[0].answers == {}


def test_an_answer_stays_with_its_own_case(store):
    one, two = with_reading(store), with_reading(store)
    answered(store, one, MoneyLeft.PAID_UNDER_THREAT)
    assert store.load(two, TODAY)[0].answers == {}


def test_the_timeline_keeps_what_the_model_had_read(store):
    case_id = with_reading(store, call("l1", "draft_bank_complaint"), drafts())
    [letter, reply] = store.outbox(case_id)
    answered(store, case_id, MoneyLeft.CREDENTIALS_TRICKED)
    statuses = {draft.id: draft.status for draft in store.outbox(case_id)}
    assert statuses.pop(letter.id) is statuses.pop(reply.id) is OutboxStatus.SUPERSEDED
    [(new, status)] = statuses.items()
    assert status is OutboxStatus.PROPOSED
    events = store._db.execute(
        "SELECT kind, data_json FROM events WHERE case_id = ? ORDER BY id", (case_id,)
    ).fetchall()
    last = {row["kind"]: json.loads(row["data_json"]) for row in events[-3:]}
    assert last == {
        "fact_answered": {
            "name": HOW, "suggested": "paid_under_threat", "answer": "credentials_tricked"},
        "action_proposed": {"id": new, "kind": "bank_complaint"},
        "action_superseded": {"ids": [letter.id, reply.id]},
    }  # fmt: skip


def test_an_answer_for_a_case_that_isnt_there(store):
    case = Case(today=TODAY)
    with pytest.raises(CaseNotFound):
        store.save_answer("nope", case, apply_answer(case, None))


def test_a_version_2_database_gets_the_answers_table(tmp_path):
    path = tmp_path / "cases.db"
    store = CaseStore(path)
    case_id = with_reading(store, drafts())
    store.close()
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE payments")
        db.execute("DROP TABLE evidence")
        db.execute("DROP TABLE answers")
        db.execute("ALTER TABLE actions DROP COLUMN story")
        db.execute("PRAGMA user_version = 2")
    store = CaseStore(path)
    case, _ = store.load(case_id, TODAY)
    assert (case.answers, len(case.outbox), len(case.known)) == ({}, 1, 4)
    assert answered(store, case_id, MoneyLeft.PAID_UNDER_THREAT).confirmed(HOW)
    store.close()
