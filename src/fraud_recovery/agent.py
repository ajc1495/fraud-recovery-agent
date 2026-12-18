"""The agent loop, built by hand: call the model, run the tools it asks for, repeat until done.

One turn of the conversation:

    messages = history + [the victim's message]
    repeat, at most max_steps times:
        response = model(system prompt, messages, tool specs)
        add the response to messages
        no tool calls?  -> the turn is over: its text is the reply
        otherwise run each tool call and add its result to messages

Guard rails, each in code:
- **Step limit.** A model can loop (call a tool, misread it, call it again...). After `max_steps`
  model calls the turn stops with a safe reply.
- **Timeout** on every model call, so a hung request can't hang the conversation.
- **Model errors don't crash the turn,** and the victim never gets a blank reply. Instead they
  get a safe reply that still points to the urgent official steps, looked up from the contacts
  allowlist.
- **A valid history, always.** Every tool call gets exactly one result before the model is
  called again, even when the call couldn't be run. Providers reject histories without that.
- **Tools run one at a time, in the order the model asked.** They are fast, and some write to
  the case, so running them in parallel would gain nothing and could make a read see a
  half-finished write. Parallel execution can come later for slow, read-only tools.

Every tool call is recorded (name, arguments, error or not) for the tool-call accuracy evaluation.
"""

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from fraud_recovery.case import Case
from fraud_recovery.contacts import load_contact_book
from fraud_recovery.llm import (
    LLM,
    AssistantMessage,
    LLMError,
    LLMRequest,
    Message,
    ToolResult,
    Usage,
    UserMessage,
)
from fraud_recovery.prompts import system_prompt
from fraud_recovery.tools import ToolRegistry

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentConfig:
    max_steps: int = 8  # model calls per turn
    max_tokens: int = 1024  # per model call
    llm_timeout_s: float = 60.0


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    step: int
    name: str
    arguments: dict[str, Any]
    is_error: bool
    result: str


# How a turn ended: a normal reply, the reply was cut off by the length limit, the model
# declined to answer, the step limit was reached, or the model failed.
StopKind = Literal["reply", "max_tokens", "refusal", "step_limit", "llm_error"]


class TurnResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    reply: str
    stopped: StopKind
    messages: tuple[Message, ...]  # the whole conversation after this turn; store it
    tool_calls: tuple[ToolCallRecord, ...]
    model_calls: int
    usage: Usage
    error: str | None = None  # why the model failed, for logs (never shown to the victim)


_CUT_OFF = (
    "Not run: your reply was cut off by the length limit before this call was complete. "
    "Try again with a shorter message."
)


class Agent:
    def __init__(self, llm: LLM, tools: ToolRegistry, config: AgentConfig | None = None) -> None:
        self.llm = llm
        self.tools = tools
        self.config = config or AgentConfig()

    async def run_turn(self, case: Case, history: Sequence[Message], user_text: str) -> TurnResult:
        messages: list[Message] = [*history, UserMessage(text=user_text)]
        tools = self.tools.specs()
        records: list[ToolCallRecord] = []
        usage = Usage()

        def finish(
            reply: str, stopped: StopKind, model_calls: int, error: str | None = None
        ) -> TurnResult:
            return TurnResult(
                reply=reply,
                stopped=stopped,
                messages=tuple(messages),
                tool_calls=tuple(records),
                model_calls=model_calls,
                usage=usage,
                error=error,
            )

        def model_failed(step: int, error: str) -> TurnResult:
            reply = _fallback_reply("Sorry, something went wrong on my side.")
            messages.append(AssistantMessage(text=reply))
            return finish(reply, "llm_error", step, error)

        for step in range(1, self.config.max_steps + 1):
            # Rebuilt for every call: the case file in it shows what the last tools changed.
            request = LLMRequest(
                system=system_prompt(case),
                messages=tuple(messages),
                tools=tools,
                max_tokens=self.config.max_tokens,
            )
            try:
                response = await asyncio.wait_for(
                    self.llm.complete(request), timeout=self.config.llm_timeout_s
                )
            except (LLMError, TimeoutError) as exc:
                return model_failed(
                    step, str(exc) or f"no answer within {self.config.llm_timeout_s:g} s"
                )
            except Exception as exc:
                # A bug in an adapter, not an expected failure. Log it in full for us; the
                # victim still gets the safe reply, never a crash in the middle of a turn.
                log.exception("unexpected error from the model call")
                return model_failed(step, f"unexpected {type(exc).__name__}")

            usage += response.usage
            message = response.message
            if not message.tool_calls and not message.text.strip():
                # Never show the victim a blank message (an empty reply, or a refusal).
                message = AssistantMessage(text=_fallback_reply("Sorry, I couldn't answer that."))
            messages.append(message)
            if not message.tool_calls:
                stopped: StopKind = "reply"
                if response.stop_reason in ("max_tokens", "refusal"):
                    stopped = response.stop_reason
                return finish(message.text, stopped, step)

            cut_off = response.stop_reason == "max_tokens"
            for call in message.tool_calls:
                if cut_off:
                    # The arguments may be incomplete, so don't run it; still answer the call.
                    result = ToolResult(
                        tool_call_id=call.id, name=call.name, content=_CUT_OFF, is_error=True
                    )
                else:
                    result = self.tools.execute(call, case)
                messages.append(result)
                records.append(
                    ToolCallRecord(
                        step=step,
                        name=call.name,
                        arguments=call.arguments,
                        is_error=result.is_error,
                        result=result.content,
                    )
                )

        reply = _fallback_reply("Sorry, I couldn't finish working that out.")
        messages.append(AssistantMessage(text=reply))
        return finish(reply, "step_limit", self.config.max_steps)


def _fallback_reply(opening: str) -> str:
    """A safe reply for when the model can't give one. The number comes from the allowlist."""
    helpline = load_contact_book().contact("ncrp_helpline").value
    return (
        f"{opening} Please try again in a minute. If the fraud happened in the last few days, "
        f"don't wait for me: call {helpline} and report it to your bank now."
    )
