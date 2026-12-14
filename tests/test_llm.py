"""The provider-neutral message types and the scripted fake model."""

import asyncio

import pytest
from pydantic import TypeAdapter

from fraud_recovery.llm import (
    AssistantMessage,
    FakeLLM,
    LLMError,
    LLMRequest,
    LLMResponse,
    Message,
    ToolCall,
    ToolResult,
    Usage,
    UserMessage,
)

REQUEST = LLMRequest(system="be brief", messages=(UserMessage(text="hi"),))


def complete(llm: FakeLLM, request: LLMRequest = REQUEST) -> LLMResponse:
    return asyncio.run(llm.complete(request))


def test_fake_llm_replies_in_order_and_records_requests():
    llm = FakeLLM([AssistantMessage(text="one"), AssistantMessage(text="two")])
    assert complete(llm).message.text == "one"
    assert complete(llm).message.text == "two"
    assert llm.requests == [REQUEST, REQUEST]
    assert llm.unused_steps == 0


def test_stop_reason_follows_the_reply():
    asks = AssistantMessage(tool_calls=(ToolCall(id="c1", name="get_case"),))
    llm = FakeLLM([asks, AssistantMessage(text="done")])
    assert complete(llm).stop_reason == "tool_use"
    assert complete(llm).stop_reason == "end_turn"


def test_fake_llm_reports_rough_usage():
    usage = complete(FakeLLM([AssistantMessage(text="hello")])).usage
    assert usage.input_tokens > 0 and usage.output_tokens > 0


def test_a_step_can_depend_on_the_request():
    llm = FakeLLM([lambda request: AssistantMessage(text=request.system.upper())])
    assert complete(llm).message.text == "BE BRIEF"


def test_a_scripted_response_is_returned_as_is():
    response = LLMResponse(
        message=AssistantMessage(text="cut"), stop_reason="max_tokens", model="fake"
    )
    assert complete(FakeLLM([response])) is response


def test_a_scripted_error_is_raised():
    with pytest.raises(LLMError, match="down"):
        complete(FakeLLM([LLMError("down")]))


def test_running_out_of_script_is_an_llm_error():
    with pytest.raises(LLMError, match="ran out"):
        complete(FakeLLM([]))


def test_messages_round_trip_through_json():
    conversation = [
        UserMessage(text="I lost money"),
        AssistantMessage(
            text="Let me save that.",
            tool_calls=(ToolCall(id="c1", name="record_facts", arguments={"x": 1}),),
        ),
        ToolResult(tool_call_id="c1", name="record_facts", content="{}", is_error=False),
    ]
    adapter = TypeAdapter(list[Message])
    assert adapter.validate_json(adapter.dump_json(conversation)) == conversation


def test_usage_adds_up():
    total = Usage(input_tokens=10, output_tokens=2) + Usage(input_tokens=5, output_tokens=1)
    assert total == Usage(input_tokens=15, output_tokens=3)
