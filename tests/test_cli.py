"""The command-line chat and the model config. Never reads the real .env: each test that builds a
model runs in an empty temporary folder."""

import asyncio
import io
from datetime import date

import numpy as np
import pytest

from fraud_recovery import cli
from fraud_recovery.agent import Agent
from fraud_recovery.bank_policies import Chunk, Fetched, load_policy_book
from fraud_recovery.case import Case
from fraud_recovery.config import PROVIDERS, ConfigError, make_llm
from fraud_recovery.llm import AssistantMessage, FakeLLM, LLMError, ToolCall, UserMessage
from fraud_recovery.openai_compat import MAX_WAIT_S
from fraud_recovery.retrieval import build_index, unit
from fraud_recovery.store import CaseStore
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
    assert make_llm("groq").max_wait_s == MAX_WAIT_S
    assert make_llm("groq", max_wait_s=65.0).max_wait_s == 65.0


def test_make_llm_refuses_unknown_providers():
    with pytest.raises(ConfigError, match="unknown provider"):
        make_llm("skynet")


def test_a_chat_continues_earlier_history_and_reports_each_turn():
    earlier = [UserMessage(text="hi"), AssistantMessage(text="Hello, how can I help?")]
    seen: list[int] = []
    turns: list[str] = []

    def reply(request):
        seen.append(len(request.messages))
        return AssistantMessage(text="ok")

    agent = Agent(FakeLLM([reply]), default_registry())
    inputs = iter(["what next?"])
    with asyncio.Runner() as runner:
        history = cli.chat(
            agent,
            Case(today=TODAY),
            runner,
            ask=lambda prompt: next(inputs, "exit"),
            say=lambda text: None,
            history=earlier,
            on_turn=lambda result: turns.append(result.reply),
        )
    assert seen == [3]  # the two earlier messages, then the new question
    assert turns == ["ok"]
    assert history[:2] == earlier and len(history) == 4


def test_the_case_line_warns_when_dates_are_after_today():
    assert cli.case_line("abc", Case(today=TODAY)) == "New case abc."
    known = {"transaction_date": date(2027, 1, 3), "gross_loss_inr": 40000}
    assert cli.case_line("abc", Case(today=TODAY, known=known)) == (
        "Continuing case abc: 2 facts saved."
    )
    early = cli.case_line("abc", Case(today=date(2026, 12, 15), known=known))
    assert "use --today with that date or later" in early and "2027-01-03" in early


def test_cases_are_listed(tmp_path, capsys):
    db = str(tmp_path / "cases.db")
    assert cli.main(["cases", "--db", db]) == 0
    assert "No saved cases yet." in capsys.readouterr().out
    store = CaseStore(db)
    case_id = store.create_case()
    store.close()
    cli.main(["cases", "--db", db])
    assert f"{case_id}  updated" in capsys.readouterr().out


def test_an_unknown_case_id_is_a_setup_problem(no_key, monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_only")  # never used: we stop before any call
    code = cli.main(["chat", "--case", "nope", "--db", str(no_key / "cases.db")])
    assert code == 2
    assert "no case with id 'nope'" in capsys.readouterr().out


def test_the_chat_command_asks_how_the_money_left_and_saves_the_answer(no_key, monkeypatch, capsys):
    class FakeModel(FakeLLM):
        async def aclose(self) -> None:
            pass

    facts = {"how_money_left": "paid_under_threat"}
    save = AssistantMessage(tool_calls=(ToolCall(id="c1", name="record_facts", arguments=facts),))
    llm = FakeModel([save, AssistantMessage(text="I'm sorry.")])
    monkeypatch.setattr(cli, "make_llm", lambda *args, **options: llm)
    monkeypatch.setattr("sys.stdin", io.StringIO("they threatened me\nyes\nexit\n"))
    db = str(no_key / "cases.db")
    assert cli.main(["chat", "--today", "2027-01-04", "--db", db]) == 0
    shown = capsys.readouterr().out
    assert 'I understood: "I made the payment myself, because someone threatened me."' in shown
    store = CaseStore(db)
    [summary] = store.list_cases()
    assert store.load(summary.id, TODAY)[0].confirmed("how_money_left")
    store.close()


# ------------------------------------------------------------------ policies


class FlatEmbedder:
    """Stands in for the real model (no download in tests): every text points the same way."""

    name = "flat"

    made: list[bool] = []

    def __init__(self, cache_dir, query_prefix=True, offline=False) -> None:
        FlatEmbedder.made.append(offline)

    def documents(self, texts):
        return unit(np.ones((len(texts), 2)))

    def query(self, text):
        return unit(np.ones(2))


PASSAGES = [
    Chunk("hdfc", 9, 10, "4. Liability", "Reported within 3 working days: zero liability."),
    Chunk("hdfc", 11, 11, "Annexure 1", "Call 1800 266 4332 for any help."),
]


@pytest.fixture
def policy_data(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "POLICY_DATA", tmp_path)
    monkeypatch.setattr(cli, "FastEmbedder", FlatEmbedder)
    return tmp_path


def test_policies_are_built_and_what_is_missing_is_said(policy_data, monkeypatch, capsys):
    monkeypatch.setattr(cli, "policy_chunks", lambda folder: (PASSAGES, ["kotak"]))
    assert cli.main(["policies", "build"]) == 0
    out = capsys.readouterr().out
    assert "Not there, or changed: kotak. Run: policies fetch" in out
    assert "2 passages from 1 policies" in out
    assert (policy_data / "index" / "chunks.json").exists()


def test_nothing_to_build_fails(policy_data, monkeypatch):
    monkeypatch.setattr(cli, "policy_chunks", lambda folder: ([], ["sbi"]))
    assert cli.main(["policies", "build"]) == 1


def test_fetch_fails_unless_every_policy_is_ok(policy_data, monkeypatch, capsys):
    results = [Fetched("sbi", "ok", "already there"), Fetched("hdfc", "changed", "saved aside")]
    monkeypatch.setattr(cli, "fetch_policies", lambda folder: results)
    assert cli.main(["policies", "fetch"]) == 1
    assert "hdfc       changed  saved aside" in capsys.readouterr().out
    monkeypatch.setattr(cli, "fetch_policies", lambda folder: results[:1])
    assert cli.main(["policies", "fetch"]) == 0


def test_search_shows_what_the_agent_would_get(policy_data, capsys):
    build_index(PASSAGES, FlatEmbedder(None)).save(policy_data / "index")
    FlatEmbedder.made.clear()
    assert cli.main(["policies", "search", "HDFC Bank", "zero liability"]) == 0
    assert FlatEmbedder.made == [True]  # searching never downloads the model
    out = capsys.readouterr().out
    assert out.startswith(load_policy_book().policies["hdfc"].citation)
    assert "1. pages 9-10  4. Liability" in out
    assert "1800 266 4332" not in out and "[contact removed]" in out
    assert cli.main(["policies", "search", "ICICI", "zero liability"]) == 1


def test_eval_scores_both_question_sets(policy_data, capsys):
    build_index(PASSAGES, FlatEmbedder(None)).save(policy_data / "index")
    assert cli.main(["policies", "eval"]) == 0
    out = capsys.readouterr().out
    assert "tune: sbi.zero can't be scored: no passages for sbi" in out
    assert "tune: hdfc.limited can't be scored: no passage answers it" in out
    assert "tune  both     1 scored  recall@5=1.00  MRR=1.00  missed: none" in out
    assert "check: no question can be scored" in out


def test_search_without_an_index_is_a_setup_problem(policy_data, capsys):
    assert cli.main(["policies", "search", "hdfc", "late"]) == 2
    assert "Setup problem" in capsys.readouterr().err
