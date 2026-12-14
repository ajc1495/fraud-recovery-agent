"""Command-line chat with the case agent, for development.

    python -m fraud_recovery chat
    python -m fraud_recovery chat --today 2027-01-04 --model openai/gpt-oss-20b

`--today` pretends it is another day, so the rules for frauds from 1 Jan 2027 can be tried
before that date arrives. The case lives in memory and is gone when the chat ends.

Free model tiers may keep what you send, so type **made-up details only**.
"""

import argparse
import asyncio
import sys
from collections.abc import Callable, Sequence
from datetime import date, datetime

from fraud_recovery.agent import Agent, AgentConfig, TurnResult
from fraud_recovery.case import Case
from fraud_recovery.config import PROVIDERS, ConfigError, make_llm
from fraud_recovery.deadlines import format_day
from fraud_recovery.llm import Message, Usage
from fraud_recovery.regime import IST
from fraud_recovery.tools import default_registry

EXIT_WORDS = frozenset({"exit", "quit", "bye"})

BANNER = """\
Fraud-recovery agent: development chat ({model})
Today is taken as {today}. Use MADE-UP details only: this runs on a free model tier.
Type 'exit' to stop."""


def chat(
    agent: Agent,
    case: Case,
    runner: asyncio.Runner,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    show_tools: bool = True,
) -> list[Message]:
    """Talk until the user types an exit word or input ends. Returns the conversation.

    Reading input happens here, in plain blocking code, so Ctrl+C works as usual. Each turn runs
    on `runner`, which keeps one event loop for the whole chat: the HTTP client's open
    connections belong to that loop, so a new loop per turn (asyncio.run) would break them.
    """
    history: list[Message] = []
    usage = Usage()
    model_calls = 0
    while True:
        try:
            text = ask("\nYou: ").strip()
        except EOFError:
            break
        if text.lower() in EXIT_WORDS:
            break
        if not text:
            continue
        result = runner.run(agent.run_turn(case, history, text))
        history = list(result.messages)
        usage += result.usage
        model_calls += result.model_calls
        if show_tools:
            for line in tool_lines(result):
                say(line)
        say(f"\nAgent: {result.reply}")
    say(
        f"\n{model_calls} model calls, {usage.input_tokens:,} tokens in, "
        f"{usage.output_tokens:,} tokens out."
    )
    return history


def tool_lines(result: TurnResult) -> list[str]:
    lines = []
    for record in result.tool_calls:
        args = ", ".join(f"{key}={value!r}" for key, value in record.arguments.items())
        outcome = f"error: {record.result[:120]}" if record.is_error else "ok"
        lines.append(f"  [tool] {record.name}({args}) -> {outcome}")
    if result.stopped != "reply":
        reason = f": {result.error}" if result.error else ""
        lines.append(f"  [stopped: {result.stopped}{reason}]")
    return lines


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m fraud_recovery")
    commands = parser.add_subparsers(dest="command", required=True)
    talk = commands.add_parser("chat", help="chat with the case agent in the terminal")
    talk.add_argument("--provider", default="groq", choices=sorted(PROVIDERS))
    talk.add_argument("--model", help="the provider's model name (default: its default model)")
    talk.add_argument(
        "--today", type=date.fromisoformat, help="pretend today is this date (YYYY-MM-DD)"
    )
    talk.add_argument("--max-steps", type=int, default=AgentConfig.max_steps)
    talk.add_argument("--hide-tools", action="store_true", help="don't print the tool calls")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # so "₹" prints even when output is piped
    args = parse_args(argv)
    try:
        llm = make_llm(args.provider, args.model)
    except ConfigError as exc:
        print(f"Setup problem: {exc}", file=sys.stderr)
        return 2
    today = args.today or datetime.now(IST).date()
    print(BANNER.format(model=llm.model, today=format_day(today)))
    agent = Agent(llm, default_registry(), AgentConfig(max_steps=args.max_steps))
    with asyncio.Runner() as runner:
        try:
            chat(agent, Case(today=today), runner, show_tools=not args.hide_tools)
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            runner.run(llm.aclose())
    return 0
