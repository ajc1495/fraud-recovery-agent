"""The LLM interface: one small, provider-neutral way to talk to a chat model.

The agent loop only ever sees the types in this file. Each provider (Claude, Groq, Gemini, ...)
gets an adapter that converts them to its own API format and back. So switching models is a
config change, and the tests run on `FakeLLM`, which costs nothing and never needs a network.

The conversation format, in short:
- a conversation is a list of messages: user messages, assistant messages and tool results;
- an assistant message can ask for tool calls, each with an id;
- every tool call gets exactly one `ToolResult` with the same id before the model is called again.

Providers differ in the details. Anthropic's API puts tool results inside a user message, while
OpenAI-style APIs (Groq, Gemini's compatible endpoint, Ollama) use a separate "tool" role. Those
differences live in the adapters, not here.
"""

from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


class ToolCall(BaseModel):
    """The model asking to run one tool with some arguments."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    # Some APIs send the arguments as a JSON string, which the model can get wrong. The adapter
    # then records why it couldn't read them, and the call is answered with that error.
    arguments_error: str | None = None


class UserMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["user"] = "user"
    text: str


class AssistantMessage(BaseModel):
    """What the model said: text for the user, tool calls, or both."""

    model_config = ConfigDict(frozen=True)

    role: Literal["assistant"] = "assistant"
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


class ToolResult(BaseModel):
    """The answer to one tool call, sent back to the model."""

    model_config = ConfigDict(frozen=True)

    role: Literal["tool"] = "tool"
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False


# A message is one of the three; `role` tells them apart when parsing stored conversations.
Message = Annotated[UserMessage | AssistantMessage | ToolResult, Field(discriminator="role")]


class ToolSpec(BaseModel):
    """How a tool is described to the model: its name, what it does, and its JSON Schema."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    input_schema: dict[str, Any]


class LLMRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    system: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...] = ()
    max_tokens: int = Field(default=1024, gt=0)


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


# Why the model stopped: it finished, it wants tools run, it hit the length limit, or it declined.
StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "other"]


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    message: AssistantMessage
    stop_reason: StopReason
    usage: Usage = Usage()
    model: str
    waited_s: float = 0.0  # time the adapter spent waiting to retry, not the model answering


class LLMError(Exception):
    """The model couldn't be reached, or sent back something unusable."""


class LLM(Protocol):
    """Anything that can answer an `LLMRequest`. Adapters implement this; nothing else is needed."""

    async def complete(self, request: LLMRequest) -> LLMResponse: ...


# One scripted step for FakeLLM: a reply, a full response, a function of the request, or an error.
ScriptStep = AssistantMessage | LLMResponse | Callable[[LLMRequest], AssistantMessage] | Exception


class FakeLLM:
    """A scripted model for tests: returns the given steps in order and records every request.

    Tests use it to drive the agent loop exactly, for example "first call record_facts, then reply",
    and then check what the loop sent to the model at each step.
    """

    def __init__(self, script: Sequence[ScriptStep], model: str = "fake") -> None:
        self._script = list(script)
        self.model = model
        self.requests: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._script:
            raise LLMError(
                "the fake model's script ran out: the agent called it more than expected"
            )
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, LLMResponse):
            return step
        message = step(request) if callable(step) else step
        return LLMResponse(
            message=message,
            stop_reason="tool_use" if message.tool_calls else "end_turn",
            # A rough stand-in (about 4 characters per token) so cost accounting can be tested.
            usage=Usage(
                input_tokens=len(request.model_dump_json()) // 4,
                output_tokens=len(message.model_dump_json()) // 4,
            ),
            model=self.model,
        )

    @property
    def unused_steps(self) -> int:
        return len(self._script)
