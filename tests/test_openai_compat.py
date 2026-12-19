"""The OpenAI-style adapter, against a mock HTTP transport: no network, no key, no waiting."""

import asyncio
import json

import httpx
import pytest

from fraud_recovery.llm import (
    AssistantMessage,
    LLMError,
    LLMRequest,
    ToolCall,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from fraud_recovery.openai_compat import (
    OpenAICompatibleLLM,
    backoff,
    from_openai_response,
    to_openai_body,
)

KEY = "gsk_not_a_real_key"
REQUEST = LLMRequest(system="be brief", messages=(UserMessage(text="hi"),))
CONNECT_ERROR = "connect error"


def completion(content=None, tool_calls=None, finish="stop") -> httpx.Response:
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    body = {
        "model": "served-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }
    return httpx.Response(200, json=body)


def failure(status: int, code: str = "", message: str = "", retry_after=None) -> httpx.Response:
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    return httpx.Response(
        status, json={"error": {"message": message, "code": code}}, headers=headers
    )


def make(*responses):
    """An adapter whose HTTP calls get `responses` in order. Returns (llm, sent, sleeps)."""
    queue = list(responses)
    sent: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        item = queue.pop(0)
        if item == CONNECT_ERROR:
            raise httpx.ConnectError("no route", request=request)
        return item

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    llm = OpenAICompatibleLLM(
        base_url="https://api.example.test/v1/",
        api_key=KEY,
        model="m",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        sleep=fake_sleep,
    )
    return llm, sent, sleeps


def complete(llm: OpenAICompatibleLLM, request: LLMRequest = REQUEST):
    return asyncio.run(llm.complete(request))


# ------------------------------------------------------------------------------- translation


def test_our_messages_become_chat_completions_messages():
    request = LLMRequest(
        system="be brief",
        messages=(
            UserMessage(text="I lost money"),
            AssistantMessage(tool_calls=(ToolCall(id="c1", name="get_case", arguments={"a": 1}),)),
            ToolResult(tool_call_id="c1", name="get_case", content="{}"),
            AssistantMessage(text="What happened?"),
            UserMessage(text="UPI"),
            AssistantMessage(tool_calls=(ToolCall(id="c2", name="nope"),)),
            ToolResult(tool_call_id="c2", name="nope", content="Unknown tool", is_error=True),
        ),
        tools=(ToolSpec(name="get_case", description="d", input_schema={"type": "object"}),),
        max_tokens=50,
    )
    body = to_openai_body(request, "m")
    assert body["model"] == "m" and body["max_tokens"] == 50
    assert body["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "I lost money"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "get_case", "arguments": '{"a": 1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
        {"role": "assistant", "content": "What happened?"},
        {"role": "user", "content": "UPI"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "nope", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "Error: Unknown tool"},
    ]
    assert body["tools"] == [
        {
            "type": "function",
            "function": {"name": "get_case", "description": "d", "parameters": {"type": "object"}},
        }
    ]


def test_no_tools_key_without_tools():
    assert "tools" not in to_openai_body(REQUEST, "m")


def test_a_text_reply_is_read_with_usage():
    llm, sent, _ = make(completion(content="Hello"))
    response = complete(llm)
    assert response.message == AssistantMessage(text="Hello")
    assert response.stop_reason == "end_turn"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (12, 3)
    assert response.model == "served-model"
    assert str(sent[0].url) == "https://api.example.test/v1/chat/completions"
    assert sent[0].headers["authorization"] == f"Bearer {KEY}"
    assert json.loads(sent[0].content)["model"] == "m"


def test_tool_calls_are_read_and_broken_arguments_are_flagged():
    llm, _, _ = make(
        completion(
            tool_calls=[
                {"id": "a", "function": {"name": "record_facts", "arguments": '{"x": 1}'}},
                {"id": "b", "function": {"name": "get_case", "arguments": '{"x": '}},
                {"id": "c", "function": {"name": "get_case", "arguments": "[1]"}},
                {"id": "d", "function": {"name": "get_case", "arguments": ""}},
            ],
            finish="tool_calls",
        )
    )
    response = complete(llm)
    first, broken, not_object, empty = response.message.tool_calls
    assert response.stop_reason == "tool_use" and response.message.text == ""
    assert (first.name, first.arguments, first.arguments_error) == ("record_facts", {"x": 1}, None)
    assert broken.arguments_error and broken.arguments == {}
    assert not_object.arguments_error == "not an object"
    assert empty.arguments == {} and empty.arguments_error is None


@pytest.mark.parametrize(
    ("finish", "expected"),
    [("stop", "end_turn"), ("length", "max_tokens"), ("content_filter", "refusal"), ("x", "other")],
)
def test_finish_reasons(finish, expected):
    assert complete(make(completion(content="hi", finish=finish))[0]).stop_reason == expected


def test_a_reply_without_a_content_key_is_empty_text():
    body = {"choices": [{"message": {"role": "assistant"}, "finish_reason": "stop"}]}
    assert from_openai_response(body, "m").message.text == ""


def test_an_unexpected_body_is_an_llm_error():
    llm, _, _ = make(httpx.Response(200, json={"choices": []}))
    with pytest.raises(LLMError, match="unexpected response"):
        complete(llm)
    llm, _, _ = make(httpx.Response(200, text="<html>oops</html>"))
    with pytest.raises(LLMError, match="isn't JSON"):
        complete(llm)


# ---------------------------------------------------------------------------------- retries


def test_a_rate_limit_waits_as_long_as_asked():
    llm, sent, sleeps = make(failure(429, retry_after=2), completion(content="ok"))
    assert complete(llm).message.text == "ok"
    assert sleeps == [2.0] and len(sent) == 2


def test_a_long_wait_such_as_a_daily_limit_becomes_an_error():
    llm, sent, sleeps = make(failure(429, message="requests per day (RPD)", retry_after=864))
    with pytest.raises(LLMError, match=r"rate limit reached: requests per day.*864 s"):
        complete(llm)
    assert sleeps == [] and len(sent) == 1


def test_the_longest_wait_can_be_raised_and_waiting_is_reported():
    """The evaluation sits out a tokens-per-minute limit; its waits aren't the model's latency."""
    llm, _, sleeps = make(failure(429, retry_after=24), CONNECT_ERROR, completion(content="ok"))
    llm.max_wait_s = 65.0
    response = complete(llm)
    assert sleeps[0] == 24.0 and len(sleeps) == 2
    assert response.waited_s == sum(sleeps)
    llm, _, _ = make(completion(content="ok"))
    assert complete(llm).waited_s == 0.0
    llm, _, sleeps = make(failure(429, retry_after=864))
    llm.max_wait_s = 65.0
    with pytest.raises(LLMError, match="864 s"):  # a daily limit still ends it
        complete(llm)


def test_server_errors_back_off_then_give_up():
    llm, sent, sleeps = make(*[failure(503)] * 4)
    with pytest.raises(LLMError, match="503"):
        complete(llm)
    assert len(sent) == 4  # the first try plus 3 retries
    assert [int(s) for s in sleeps] == [1, 2, 4]


def test_network_errors_are_retried():
    llm, sent, sleeps = make(CONNECT_ERROR, completion(content="ok"))
    assert complete(llm).message.text == "ok"
    assert len(sleeps) == 1
    llm, _, _ = make(*[CONNECT_ERROR] * 4)
    with pytest.raises(LLMError, match="couldn't reach the model API"):
        complete(llm)


def test_a_broken_tool_call_from_the_model_is_retried():
    llm, sent, _ = make(failure(400, code="tool_use_failed"), completion(content="ok"))
    assert complete(llm).message.text == "ok" and len(sent) == 2


def test_other_errors_are_not_retried_and_never_show_the_key():
    llm, sent, sleeps = make(failure(401, message="Invalid API Key"))
    with pytest.raises(LLMError, match="401: check the API key in .env: Invalid API Key") as error:
        complete(llm)
    assert KEY not in str(error.value)
    assert len(sent) == 1 and sleeps == []
    assert KEY not in repr(llm)


def test_backoff_grows_with_jitter():
    for attempt, base in enumerate([1, 2, 4, 8]):
        assert base <= backoff(attempt) <= base + 0.5


@pytest.mark.parametrize(
    "data",
    [
        {"choices": [{"message": {"tool_calls": [
            {"id": "", "function": {"name": "get_case", "arguments": "{}"}}]}}]},
        {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": None}},
        {"choices": [{"message": {"content": [{"type": "text", "text": "hi"}]}}]},
    ],
)  # fmt: skip
def test_a_malformed_reply_is_an_llm_error_not_a_crash(data):
    # These used to raise Pydantic's ValidationError, which the agent loop didn't catch.
    with pytest.raises(LLMError, match="unexpected response"):
        from_openai_response(data, "m")
