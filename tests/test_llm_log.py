"""Every model call is reported: tokens, cost, latency, and errors too."""

import asyncio
from datetime import date

import pytest

from fraud_recovery.agent import Agent, AgentConfig
from fraud_recovery.case import Case
from fraud_recovery.llm import (
    AssistantMessage,
    FakeLLM,
    LLMError,
    LLMRequest,
    LLMResponse,
    UserMessage,
)
from fraud_recovery.llm_log import LLMCall, LoggedLLM, Prices
from fraud_recovery.tools import default_registry

REQUEST = LLMRequest(system="be brief", messages=(UserMessage(text="hi"),))
HAIKU_PRICES = Prices(input_per_mtok=0.10, output_per_mtok=0.50)  # Claude Haiku 5.5, per the docs


def ticking(*times: float):
    values = iter(times)
    return lambda: next(values)


def test_a_call_is_logged_with_tokens_cost_and_latency():
    calls: list[LLMCall] = []
    llm = LoggedLLM(FakeLLM([AssistantMessage(text="hello")]), calls.append, HAIKU_PRICES)
    llm._clock = ticking(10.0, 10.25)
    response = asyncio.run(llm.complete(REQUEST))
    [logged] = calls
    assert (logged.model, logged.latency_ms, logged.stop_reason) == ("fake", 250, "end_turn")
    assert logged.input_tokens == response.usage.input_tokens > 0
    expected = (logged.input_tokens * 0.10 + logged.output_tokens * 0.50) / 1e6
    assert logged.cost_usd == pytest.approx(expected)


def test_free_tiers_cost_nothing():
    calls: list[LLMCall] = []
    asyncio.run(LoggedLLM(FakeLLM([AssistantMessage(text="hi")]), calls.append).complete(REQUEST))
    assert calls[0].cost_usd == 0.0


def test_a_failed_call_is_logged_and_still_raised():
    calls: list[LLMCall] = []
    llm = LoggedLLM(FakeLLM([LLMError("rate limit reached")]), calls.append)
    with pytest.raises(LLMError, match="rate limit"):
        asyncio.run(llm.complete(REQUEST))
    assert calls[0].error == "rate limit reached"
    assert (calls[0].input_tokens, calls[0].cost_usd) == (0, 0.0)


class SlowLLM:
    model = "slow"

    async def complete(self, request: LLMRequest) -> LLMResponse:
        await asyncio.sleep(10)
        raise AssertionError("unreachable")


def test_a_timed_out_call_is_logged():
    calls: list[LLMCall] = []
    llm = LoggedLLM(SlowLLM(), calls.append)

    async def run() -> None:
        await asyncio.wait_for(llm.complete(REQUEST), timeout=0.01)

    with pytest.raises(TimeoutError):
        asyncio.run(run())
    assert calls[0].model == "slow"
    assert calls[0].error == "CancelledError"


def test_the_agent_loop_logs_every_call_without_knowing_it():
    calls: list[LLMCall] = []
    llm = LoggedLLM(FakeLLM([AssistantMessage(text="hello")]), calls.append)
    agent = Agent(llm, default_registry(), AgentConfig())
    result = asyncio.run(agent.run_turn(Case(today=date(2027, 1, 4)), [], "hi"))
    assert len(calls) == result.model_calls == 1


def test_closing_reaches_the_wrapped_model():
    closed = []

    class Closable(FakeLLM):
        async def aclose(self) -> None:
            closed.append(True)

    asyncio.run(LoggedLLM(Closable([]), lambda call: None).aclose())
    assert closed == [True]
