"""The case store: facts and the conversation survive between sessions, one transaction per turn."""

import asyncio
import sqlite3
from datetime import date, datetime
from decimal import Decimal

import pytest

from fraud_recovery.agent import Agent
from fraud_recovery.case import Case
from fraud_recovery.deadlines import BankOutcome
from fraud_recovery.llm import AssistantMessage, FakeLLM, LLMRequest, ToolCall
from fraud_recovery.llm_log import LLMCall
from fraud_recovery.store import CaseNotFound, CaseStore
from fraud_recovery.tools import default_registry

TODAY = date(2027, 1, 4)
STORY = {"transaction_date": "2027-01-03", "gross_loss_inr": 40000, "victim_is_individual": True}


def call(call_id: str, name: str, **arguments) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def asks(*calls: ToolCall) -> AssistantMessage:
    return AssistantMessage(tool_calls=calls)


def says(text: str) -> AssistantMessage:
    return AssistantMessage(text=text)


def run_turn(store: CaseStore, case_id: str, script, text: str):
    """One turn as the chat does it: load the case, run the agent, save the turn."""
    case, history = store.load(case_id, TODAY)
    result = asyncio.run(Agent(FakeLLM(script), default_registry()).run_turn(case, history, text))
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
        "gross_loss_inr": Decimal("40000.50"),
        "reported_to_bank_on": date(2027, 1, 4),
        "bank_replied_on": date(2027, 1, 20),
        "bank_outcome": BankOutcome.REJECTED,
        "bank_complaint_number": "CMP12345",
    }
    case = Case(today=date(2027, 1, 20), known=dict(known))
    result = asyncio.run(Agent(FakeLLM([says("ok")]), default_registry()).run_turn(case, [], "hi"))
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
