"""The command-line chat and the model config. Never reads the real .env: each test that builds a
model runs in an empty temporary folder."""

import asyncio
from datetime import date

import pytest

from fraud_recovery import cli
from fraud_recovery.agent import Agent
from fraud_recovery.case import Case
from fraud_recovery.config import PROVIDERS, ConfigError, make_llm
from fraud_recovery.llm import AssistantMessage, FakeLLM, LLMError, ToolCall
from fraud_recovery.tools import default_registry

TODAY = date(2027, 1, 4)


@pytest.fixture
def no_key(monkeypatch, tmp_path):
    """No GROQ_API_KEY anywhere, and it is restored afterwards even if a .env sets it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "placeholder")  # so monkeypatch restores the original
    monkeypatch.delenv("GROQ_API_KEY")
    return tmp_path


def run_chat(llm, lines, show_tools=True):
    inputs = iter(lines)
    said: list[str] = []

    def ask(prompt: str) -> str:
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError from None

    agent = Agent(llm, default_registry())
    with asyncio.Runner() as runner:
        history = cli.chat(agent, Case(today=TODAY), runner, ask, said.append, show_tools)
    return said, history


def test_a_chat_shows_tool_calls_replies_and_totals():
    llm = FakeLLM(
        [
            AssistantMessage(
                tool_calls=(ToolCall(id="c1", name="record_facts", arguments={"bad": 1}),)
            ),
            AssistantMessage(text="Please tell me the date."),
        ]
    )
    said, history = run_chat(llm, ["I lost money", "exit", "never read"])
    assert said[0].startswith("  [tool] record_facts(bad=1) -> error: Invalid arguments")
    assert said[1] == "\nAgent: Please tell me the date."
    assert said[-1].startswith("\n2 model calls,")
    assert len(history) == 4


def test_blank_lines_are_skipped_and_end_of_input_stops():
    llm = FakeLLM([AssistantMessage(text="Hello")])
    said, _ = run_chat(llm, ["", "   ", "hi"], show_tools=False)
    assert said == ["\nAgent: Hello", said[-1]]
    assert len(llm.requests) == 1


def test_a_failed_turn_shows_why():
    said, _ = run_chat(FakeLLM([LLMError("rate limit reached")]), ["hi"])
    assert said[0] == "  [stopped: llm_error: rate limit reached]"
    assert "1930" in said[1]


def test_arguments():
    args = cli.parse_args(["chat", "--today", "2027-01-04", "--model", "x", "--hide-tools"])
    assert (args.today, args.model, args.hide_tools, args.provider) == (TODAY, "x", True, "groq")
    with pytest.raises(SystemExit):
        cli.parse_args(["chat", "--today", "4 Jan"])


def test_a_missing_key_is_a_setup_problem(no_key, capsys):
    assert cli.main(["chat"]) == 2
    error = capsys.readouterr().err
    assert "GROQ_API_KEY is not set" in error and "console.groq.com/keys" in error


def test_make_llm_reads_the_key_from_a_dotenv_file(no_key):
    (no_key / ".env").write_text("GROQ_API_KEY=gsk_from_file\n", encoding="utf-8")
    llm = make_llm("groq")
    assert llm.model == PROVIDERS["groq"].default_model
    assert llm.base_url == "https://api.groq.com/openai/v1"
    assert make_llm("groq", "openai/gpt-oss-20b").model == "openai/gpt-oss-20b"


def test_make_llm_refuses_unknown_providers():
    with pytest.raises(ConfigError, match="unknown provider"):
        make_llm("skynet")
