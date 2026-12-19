"""Adapter for OpenAI-style chat APIs: Groq today; Gemini's compatible endpoint or a local
Ollama later, with only a different base URL and key.

It does three jobs:
1. **Translate** our provider-neutral messages into the "chat completions" format and back.
   Differences from our format: the system prompt is the first message; tool-call arguments
   travel as a JSON *string*; tool results use a "tool" role and have no error flag.
2. **Retry** what is worth retrying: rate limits (429), server errors (5xx), network failures,
   and Groq's "tool_use_failed" (the model wrote a broken tool call; a second try usually works).
   It waits as long as the provider asks (the `retry-after` header), or backs off exponentially
   with jitter, but never waits long: a daily limit becomes an error with a clear message.
3. **Turn every failure into `LLMError`**, so the agent loop needs to know only one error type.
   Error messages never include request headers, so the API key can't leak into logs.
"""

import asyncio
import json
import random
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from fraud_recovery.llm import (
    AssistantMessage,
    LLMError,
    LLMRequest,
    LLMResponse,
    StopReason,
    ToolCall,
    ToolResult,
    Usage,
    UserMessage,
)

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
# Longer waits (such as a daily limit) become an error instead: a victim can't wait minutes. The
# evaluation, where nobody is waiting, allows more.
MAX_WAIT_S = 20.0

_STOP_REASONS: dict[str, StopReason] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


class OpenAICompatibleLLM:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        max_retries: int = 3,
        max_wait_s: float = MAX_WAIT_S,
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_retries = max_retries
        self.max_wait_s = max_wait_s
        self._api_key = api_key
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._sleep = sleep  # tests pass a fake, so they don't really wait

    def __repr__(self) -> str:  # never show the key
        return f"OpenAICompatibleLLM(base_url={self.base_url!r}, model={self.model!r})"

    async def complete(self, request: LLMRequest) -> LLMResponse:
        data, waited = await self._post(to_openai_body(request, self.model))
        return from_openai_response(data, self.model).model_copy(update={"waited_s": waited})

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """The response's JSON, and how many seconds were spent waiting between tries."""
        waited = 0.0
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        for attempt in range(self.max_retries + 1):
            last_try = attempt == self.max_retries
            try:
                response = await self._client.post(url, json=body, headers=headers)
            except httpx.TransportError as exc:  # couldn't connect, or timed out
                if last_try:
                    raise LLMError(f"couldn't reach the model API ({type(exc).__name__})") from None
                wait = backoff(attempt)
                await self._sleep(wait)
                waited += wait
                continue
            if response.status_code == 200:
                try:
                    return response.json(), waited
                except ValueError:
                    raise LLMError("the model API sent back something that isn't JSON") from None
            if not _retryable(response) or last_try:
                raise LLMError(describe_failure(response))
            wait = retry_wait(response, attempt)
            if wait > self.max_wait_s:
                raise LLMError(f"{describe_failure(response)} (it asks to wait {wait:.0f} s)")
            await self._sleep(wait)
            waited += wait
        raise AssertionError("unreachable")  # the loop always returns or raises


def to_openai_body(request: LLMRequest, model: str) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": request.system}]
    for message in request.messages:
        match message:
            case UserMessage():
                messages.append({"role": "user", "content": message.text})
            case AssistantMessage():
                item: dict[str, Any] = {"role": "assistant", "content": message.text or None}
                if message.tool_calls:
                    item["tool_calls"] = [_openai_tool_call(call) for call in message.tool_calls]
                messages.append(item)
            case ToolResult():
                # This format has no error flag, so errors are marked in the text.
                content = f"Error: {message.content}" if message.is_error else message.content
                messages.append(
                    {"role": "tool", "tool_call_id": message.tool_call_id, "content": content}
                )
    body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": request.max_tokens}
    if request.tools:
        body["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in request.tools
        ]
    return body


def _openai_tool_call(call: ToolCall) -> dict[str, Any]:
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
    }


def from_openai_response(data: dict[str, Any], model: str) -> LLMResponse:
    try:
        choice = data["choices"][0]
        message = choice["message"]
        calls = tuple(_tool_call(item) for item in message.get("tool_calls") or ())
        usage = data.get("usage") or {}
        return LLMResponse(
            message=AssistantMessage(text=message.get("content") or "", tool_calls=calls),
            stop_reason=_STOP_REASONS.get(choice.get("finish_reason"), "other"),
            usage=Usage(
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
            ),
            model=data.get("model") or model,
        )
    except KeyError as exc:
        raise LLMError(f"unexpected response from the model API (missing {exc})") from None
    except (IndexError, TypeError, ValueError) as exc:
        # ValueError includes Pydantic's ValidationError: an empty tool call id, a null token
        # count or a list as content got past the checks above and crashed the turn.
        raise LLMError(f"unexpected response from the model API ({type(exc).__name__})") from None


def _tool_call(item: dict[str, Any]) -> ToolCall:
    function = item["function"]
    raw = function.get("arguments") or "{}"
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError as exc:
        return ToolCall(id=item["id"], name=function["name"], arguments_error=exc.msg)
    if not isinstance(arguments, dict):
        return ToolCall(id=item["id"], name=function["name"], arguments_error="not an object")
    return ToolCall(id=item["id"], name=function["name"], arguments=arguments)


def _error_info(response: httpx.Response) -> tuple[str, str]:
    """The provider's own error message and code, if the body has them."""
    try:
        error = response.json().get("error") or {}
        return str(error.get("message") or ""), str(error.get("code") or "")
    except (ValueError, AttributeError):
        return "", ""


def _retryable(response: httpx.Response) -> bool:
    if response.status_code in RETRY_STATUSES:
        return True
    return response.status_code == 400 and _error_info(response)[1] == "tool_use_failed"


def describe_failure(response: httpx.Response) -> str:
    message, _ = _error_info(response)
    hint = {
        401: "check the API key in .env",
        404: "check the model name",
        429: "rate limit reached",
    }.get(response.status_code, "")
    parts = [f"model API error {response.status_code}", hint, message[:300]]
    return ": ".join(part for part in parts if part)


def retry_wait(response: httpx.Response, attempt: int) -> float:
    """How long to wait before the next try: what the provider asks for, else exponential."""
    try:
        return max(0.0, float(response.headers["retry-after"]))
    except (KeyError, ValueError):
        return backoff(attempt)


def backoff(attempt: int) -> float:
    """1 s, 2 s, 4 s... plus up to 0.5 s of random jitter, so clients don't retry in lockstep."""
    return 2.0**attempt + random.uniform(0, 0.5)
