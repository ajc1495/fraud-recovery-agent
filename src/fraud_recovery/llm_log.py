"""Logging every model call: tokens, cost, latency and errors.

`LoggedLLM` wraps any LLM and reports each call to a callback (the case store saves it in
`llm_calls`). It is a decorator in the design-pattern sense: the agent loop doesn't change, and
it can't forget to log, because every call goes through the wrapper. Failed calls are logged
too, and then re-raised, so the loop still sees the same error.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

from fraud_recovery.llm import LLM, LLMRequest, LLMResponse


@dataclass(frozen=True)
class Prices:
    """US dollars per million tokens. Free tiers cost nothing."""

    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1e6


@dataclass(frozen=True)
class LLMCall:
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int  # the whole call, as the victim feels it
    stop_reason: str | None = None
    error: str | None = None
    waited_ms: int = 0  # the part spent waiting to retry (a rate limit); for the eval, not stored


class LoggedLLM:
    def __init__(
        self,
        inner: LLM,
        on_call: Callable[[LLMCall], None],
        prices: Prices = Prices(),
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.inner = inner
        self.on_call = on_call
        self.prices = prices
        self._clock = clock

    @property
    def model(self) -> str:
        return getattr(self.inner, "model", "unknown")

    async def complete(self, request: LLMRequest) -> LLMResponse:
        start = self._clock()
        try:
            response = await self.inner.complete(request)
        except BaseException as exc:  # also a timeout's cancellation: the call still happened
            error = str(exc) or type(exc).__name__
            self.on_call(LLMCall(self.model, 0, 0, 0.0, self._elapsed_ms(start), error=error))
            raise
        usage = response.usage
        self.on_call(
            LLMCall(
                model=response.model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=self.prices.cost(usage.input_tokens, usage.output_tokens),
                latency_ms=self._elapsed_ms(start),
                stop_reason=response.stop_reason,
                waited_ms=round(response.waited_s * 1000),
            )
        )
        return response

    async def aclose(self) -> None:
        close = getattr(self.inner, "aclose", None)
        if close is not None:
            await close()

    def _elapsed_ms(self, start: float) -> int:
        return round((self._clock() - start) * 1000)
