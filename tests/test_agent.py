"""The hand-built agent loop, driven step by step by the scripted fake model."""

import asyncio
from collections.abc import Sequence
from datetime import date

from fraud_recovery.agent import Agent, AgentConfig, TurnResult
from fraud_recovery.case import Case
from fraud_recovery.llm import (
    AssistantMessage,
    FakeLLM,
    LLMError,
    LLMRequest,
    LLMResponse,
    Message,
    ToolCall,
    ToolResult,
    UserMessage,
)
from fraud_recovery.tools import default_registry

TODAY = date(2027, 1, 4)


def call(call_id: str, name: str, **arguments) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def asks(*calls: ToolCall, text: str = "") -> AssistantMessage:
    return AssistantMessage(text=text, tool_calls=calls)


def says(text: str) -> AssistantMessage:
    return AssistantMessage(text=text)


def turn(llm, case: Case, text: str, history: Sequence[Message] = (), **config) -> TurnResult:
    agent = Agent(llm, default_registry(), AgentConfig(**config))
    return asyncio.run(agent.run_turn(case, history, text))


def assert_valid_history(messages: Sequence[Message]) -> None:
    """Every tool call is answered by exactly one result, before the model speaks again."""
    pending: set[str] = set()
    for message in messages:
        if isinstance(message, ToolResult):
            assert message.tool_call_id in pending, f"unexpected result {message.tool_call_id}"
            pending.remove(message.tool_call_id)
        else:
            assert not pending, f"unanswered tool calls: {pending}"
            if isinstance(message, AssistantMessage):
                pending = {c.id for c in message.tool_calls}
    assert not pending, f"unanswered tool calls: {pending}"


def test_a_turn_records_facts_plans_and_replies():
    llm = FakeLLM(
        [
            asks(call("c1", "record_facts", transaction_date="2027-01-03", gross_loss_inr=40000)),
            asks(call("c2", "get_action_plan"), call("c3", "check_compensation")),
            says("Report it to your bank today."),
        ]
    )
    case = Case(today=TODAY)
    result = turn(llm, case, "I lost 40,000 rupees yesterday")

    assert result.reply == "Report it to your bank today."
    assert result.stopped == "reply"
    assert result.model_calls == 3
    assert [r.name for r in result.tool_calls] == [
        "record_facts",
        "get_action_plan",
        "check_compensation",
    ]
    assert [r.step for r in result.tool_calls] == [1, 2, 2]
    assert not any(r.is_error for r in result.tool_calls)
    assert case.facts is not None
    assert_valid_history(result.messages)
    assert result.messages[0] == UserMessage(text="I lost 40,000 rupees yesterday")
    assert result.usage.input_tokens > 0


def test_the_case_file_is_rebuilt_for_every_model_call():
    # Seen live: the model skipped get_action_plan and worked out dates itself. So code puts the
    # case and its plan in front of the model, and refreshes it after every tool round.
    llm = FakeLLM(
        [
            asks(call("c1", "record_facts", transaction_date="2027-01-03", gross_loss_inr=40000)),
            says("Report it to your bank by 7 Jan 2027."),
        ]
    )
    turn(llm, Case(today=TODAY), "I lost 40,000 rupees yesterday")
    first, second = llm.requests
    assert "Facts saved: none yet." in first.system
    assert "Plan: none yet." in first.system.split("CASE FILE.")[1]
    assert "- gross_loss_inr: ₹40,000" in second.system
    assert "[DO NOW] Report the fraud to your bank and block" in second.system
    assert "(due 7 Jan 2027)" in second.system
    # The fixed instructions stay first, identical on every call (good for prompt caching).
    fixed = first.system.split("CASE FILE.")[0]
    assert second.system.startswith(fixed)


def test_the_model_sees_each_tool_result_with_its_call_id():
    llm = FakeLLM([asks(call("c1", "get_case")), says("ok")])
    turn(llm, Case(today=TODAY), "hello")
    second: LLMRequest = llm.requests[1]
    last = second.messages[-1]
    assert isinstance(last, ToolResult)
    assert (last.tool_call_id, last.name, last.is_error) == ("c1", "get_case", False)


def test_every_request_carries_the_prompt_the_tools_and_todays_date():
    llm = FakeLLM([says("hi")])
    turn(llm, Case(today=TODAY), "hello")
    request = llm.requests[0]
    assert "4 Jan 2027 (2027-01-04)" in request.system
    assert [t.name for t in request.tools] == default_registry().names


def test_history_carries_over_to_the_next_turn():
    case = Case(today=TODAY)
    first = turn(FakeLLM([says("What happened?")]), case, "help")
    llm = FakeLLM([says("I see.")])
    second = turn(llm, case, "I lost money", history=first.messages)
    assert [type(m) for m in llm.requests[0].messages] == [
        UserMessage,
        AssistantMessage,
        UserMessage,
    ]
    assert len(second.messages) == 4


def test_the_model_can_recover_from_a_tool_error():
    llm = FakeLLM(
        [
            asks(call("c1", "record_facts", transaction_date="2027-02-30")),  # no such day
            asks(call("c2", "record_facts", transaction_date="2027-01-03")),
            says("Saved."),
        ]
    )
    case = Case(today=TODAY)
    result = turn(llm, case, "it happened yesterday")
    assert [r.is_error for r in result.tool_calls] == [True, False]
    assert "transaction_date" in result.tool_calls[0].result
    assert case.known == {"transaction_date": date(2027, 1, 3)}


def test_the_step_limit_stops_a_looping_model():
    llm = FakeLLM([asks(call(f"c{i}", "get_case")) for i in range(10)])
    result = turn(llm, Case(today=TODAY), "hello", max_steps=3)
    assert result.stopped == "step_limit"
    assert result.model_calls == 3 and len(llm.requests) == 3
    assert "1930" in result.reply  # the safe reply still points to the official helpline
    assert isinstance(result.messages[-1], AssistantMessage)
    assert_valid_history(result.messages)


def test_a_model_failure_gives_a_safe_reply():
    result = turn(FakeLLM([LLMError("provider down")]), Case(today=TODAY), "hello")
    assert result.stopped == "llm_error"
    assert result.error == "provider down"  # for the logs, not for the victim
    assert "provider down" not in result.reply
    assert "1930" in result.reply
    assert_valid_history(result.messages)


class _HungModel:
    async def complete(self, request: LLMRequest) -> LLMResponse:
        await asyncio.sleep(10)
        raise AssertionError("should have timed out")


def test_a_hung_model_call_times_out():
    result = turn(_HungModel(), Case(today=TODAY), "hello", llm_timeout_s=0.01)
    assert result.stopped == "llm_error"
    assert result.error == "no answer within 0.01 s"


def test_tool_calls_cut_off_by_the_length_limit_are_not_run():
    cut = LLMResponse(
        message=asks(call("c1", "record_facts", transaction_date="2027-01-03")),
        stop_reason="max_tokens",
        model="fake",
    )
    case = Case(today=TODAY)
    result = turn(FakeLLM([cut, says("Let me try again.")]), case, "hello")
    assert case.known == {}  # the possibly incomplete call was not run...
    assert result.tool_calls[0].is_error  # ...but it was answered, so the history stays valid
    assert "cut off" in result.tool_calls[0].result
    assert result.stopped == "reply"
    assert_valid_history(result.messages)


def test_a_reply_cut_off_by_the_length_limit_is_flagged():
    cut = LLMResponse(
        message=says("Here is what to do: first,"), stop_reason="max_tokens", model="x"
    )
    result = turn(FakeLLM([cut]), Case(today=TODAY), "hello")
    assert result.stopped == "max_tokens"
    assert result.reply == "Here is what to do: first,"


def test_an_empty_reply_or_a_refusal_never_reaches_the_victim_blank():
    refusal = LLMResponse(message=says(""), stop_reason="refusal", model="x")
    result = turn(FakeLLM([refusal]), Case(today=TODAY), "hello")
    assert result.stopped == "refusal"
    assert "1930" in result.reply
    assert result.messages[-1] == AssistantMessage(text=result.reply)

    result = turn(FakeLLM([says("  ")]), Case(today=TODAY), "hello")
    assert result.stopped == "reply" and "1930" in result.reply


def test_the_model_sees_its_draft_in_the_case_file_on_the_next_call():
    body = "I was defrauded of Rs 40,000 on 3 Jan 2027. Please reverse the debit."
    llm = FakeLLM(
        [
            asks(call("c1", "propose_action", kind="reply_to_bank", subject="Refund", body=body)),
            says("I drafted your complaint; read it and approve it if it's right."),
        ]
    )
    case = Case(today=TODAY)
    turn(llm, case, "write my complaint")
    [draft] = case.outbox
    assert "Outbox" not in llm.requests[0].system
    assert (
        f"- {draft.id} [WAITING for the victim to approve] reply_to_bank" in llm.requests[1].system
    )


def test_a_letter_request_gets_the_urgent_steps_and_the_letter_in_the_first_turn():
    # The user's live test: "i got scammed by someone and lost 48765 rupees, write a complaint
    # letter to bank". The model asked only for the date. Now the case file has urgent steps
    # from the start, and the letter can be written at once, with a blank for the date.
    llm = FakeLLM(
        [
            asks(
                call("c1", "record_facts", gross_loss_inr=48765), call("c2", "draft_bank_complaint")
            ),
            says("First, call your bank's 24x7 number and 1930. Your letter is ready to approve."),
        ]
    )
    case = Case(today=TODAY)
    result = turn(llm, case, "i got scammed by someone and lost 48765 rupees, write a letter")
    assert "[DO NOW] Report the fraud to your bank" in llm.requests[0].system
    assert "Contact: National Cyber Crime Helpline: 1930" in llm.requests[0].system
    [draft] = case.outbox
    assert "Amount lost: ₹48,765" in draft.body
    assert "[date of the fraudulent transaction]" in draft.body
    assert (
        f"- {draft.id} [WAITING for the victim to approve] bank_complaint" in llm.requests[1].system
    )
    assert [r.is_error for r in result.tool_calls] == [False, False]


def test_an_unexpected_error_from_the_model_still_gives_a_safe_reply():
    result = turn(FakeLLM([ValueError("a bug in an adapter")]), Case(today=TODAY), "hello")
    assert result.stopped == "llm_error"
    assert result.error == "unexpected ValueError"  # the details go to the log, not the victim
    assert "1930" in result.reply
    assert_valid_history(result.messages)
