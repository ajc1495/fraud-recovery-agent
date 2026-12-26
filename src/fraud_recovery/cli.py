"""Command-line chat with the case agent, for development.

    python -m fraud_recovery chat
    python -m fraud_recovery chat --today 2027-01-04 --model openai/gpt-oss-20b
    python -m fraud_recovery chat --today 2027-01-04 --case 3f9c2a1b7d4e   (continue a case)
    python -m fraud_recovery cases                                         (list saved cases)
    python -m fraud_recovery eval --list                                   (the eval scenarios)
    python -m fraud_recovery eval --model openai/gpt-oss-20b               (run the evaluation)
    python -m fraud_recovery policies fetch | build                        (the banks' policies)
    python -m fraud_recovery policies search hdfc "reported after 5 days"
    python -m fraud_recovery policies eval                                 (measure the search)
    python -m fraud_recovery evidence eval                                 (measure the SMS reader)

In the chat, lines starting with "/" are commands for the app, not messages to the agent:
/outbox, /show, /approve and the rest let the victim read and approve the drafts the agent
writes (see commands.py); /sms and /screenshot add their bank's messages (evidence_flow.py).
Type /help for the list.

`--today` pretends it is another day, so the rules for frauds from 1 Jan 2027 can be tried
before that date arrives. Cases are saved in a local SQLite database (`--db`, by default
data/local/cases.db, which git ignores), so a chat can stop and continue later.

Free model tiers may keep what you send, so type **made-up details only**.
"""

import argparse
import asyncio
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path

from fraud_recovery.agent import Agent, AgentConfig, TurnResult
from fraud_recovery.bank_policies import fetch_policies, load_policy_book, policy_chunks
from fraud_recovery.case import Case
from fraud_recovery.commands import HowCheck, OutboxCommands, new_draft_lines, saved_line
from fraud_recovery.config import GROQ_MODELS, PROVIDERS, ConfigError, make_llm
from fraud_recovery.deadlines import format_day
from fraud_recovery.evals.evidence import SETS as EVIDENCE_SETS
from fraud_recovery.evals.evidence import evaluate as evaluate_evidence
from fraud_recovery.evals.evidence import format_report as format_evidence_report
from fraud_recovery.evals.evidence import load_cases as load_evidence_cases
from fraud_recovery.evals.retrieval import SETS, K, check_questions, evaluate, load_questions
from fraud_recovery.evals.runner import (
    EVAL_LLM_TIMEOUT_S,
    EVAL_MAX_WAIT_S,
    ScenarioRun,
    format_summary,
    run_all,
    run_line,
    save,
    summarize,
)
from fraud_recovery.evals.scenarios import ScenarioError, load_scenarios, select
from fraud_recovery.evidence_flow import EvidenceCommands
from fraud_recovery.llm import Message, Usage
from fraud_recovery.llm_log import LoggedLLM
from fraud_recovery.regime import IST
from fraud_recovery.retrieval import (
    MODEL_CACHE,
    POLICY_DATA,
    FastEmbedder,
    Mode,
    PolicyIndex,
    SearchUnavailable,
    build_index,
    load_index,
)
from fraud_recovery.safety import redact_contacts
from fraud_recovery.store import CaseNotFound, CaseStore
from fraud_recovery.tools import default_registry

DEFAULT_DB = "data/local/cases.db"
DEFAULT_EVAL_DIR = "data/local/evals"

EXIT_WORDS = frozenset({"exit", "quit", "bye"})

BANNER = """\
Fraud-recovery agent: development chat ({model})
Today is taken as {today}. Use MADE-UP details only: this runs on a free model tier.
{case_line}
Type /help for the commands, 'exit' to stop."""


def chat(
    agent: Agent,
    case: Case,
    runner: asyncio.Runner,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    show_tools: bool = True,
    history: Sequence[Message] = (),
    on_turn: Callable[[TurnResult], None] | None = None,
    on_command: Callable[[str], str | None] | None = None,
    on_check: Callable[[], str | None] | None = None,
) -> list[Message]:
    """Talk until the user types an exit word or input ends. Returns the conversation.

    `history` continues an earlier conversation; `on_turn` is called after every turn (the
    command-line chat saves the turn there). Lines starting with "/" go to `on_command` and
    never to the model. `on_check` runs after each reply, for what the app itself asks the victim.
    Both may return a message for the agent, which is sent as the victim's next one.

    Reading input happens here, in plain blocking code, so Ctrl+C works as usual. Each turn runs
    on `runner`, which keeps one event loop for the whole chat: the HTTP client's open
    connections belong to that loop, so a new loop per turn (asyncio.run) would break them.
    """
    history = list(history)
    usage = Usage()
    model_calls = 0
    queued: str | None = None
    while True:
        if queued is not None:
            text, queued = queued, None
            say(f"\nYou: {text}")
        else:
            try:
                text = ask("\nYou: ").strip()
            except EOFError:
                break
        if text.lower() in EXIT_WORDS:
            break
        if not text:
            continue
        if text.startswith("/"):
            if on_command is None:
                say("There are no commands here.")
            else:
                queued = on_command(text)
            continue
        before = {draft.id for draft in case.outbox}
        known = dict(case.known)
        result = runner.run(agent.run_turn(case, history, text))
        history = list(result.messages)
        if on_turn is not None:
            on_turn(result)
        usage += result.usage
        model_calls += result.model_calls
        if show_tools:
            for line in tool_lines(result):
                say(line)
        say(f"\nAgent: {result.reply}")
        if line := saved_line(known, case):
            say(line)
        for line in new_draft_lines(before, case):
            say(line)
        if on_check is not None:
            queued = on_check()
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
    if result.masked:
        lines.append(f"  [safety] masked in your message: {', '.join(result.masked)}")
    for problem in result.blocked:
        lines.append(f"  [safety] reply refused: {problem}")
    if result.ungrounded:
        lines.append(f"  [safety] numbers found nowhere else: {', '.join(result.ungrounded)}")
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
    talk.add_argument("--case", help="continue the saved case with this id")
    talk.add_argument("--db", default=DEFAULT_DB, help=f"SQLite file (default: {DEFAULT_DB})")
    listing = commands.add_parser("cases", help="list the saved cases")
    listing.add_argument("--db", default=DEFAULT_DB, help=f"SQLite file (default: {DEFAULT_DB})")
    evaluate = commands.add_parser("eval", help="run the evaluation scenarios against a model")
    evaluate.add_argument("--provider", default="groq", choices=sorted(PROVIDERS))
    evaluate.add_argument("--model", help="the provider's model name (default: its default model)")
    evaluate.add_argument(
        "--scenario", action="append", help="run only this scenario (repeat for several)"
    )
    evaluate.add_argument("--list", action="store_true", help="list the scenarios and stop")
    evaluate.add_argument(
        "--simulated",
        action="store_true",
        help="victims played by a second model from hidden cards, instead of scripted ones",
    )
    evaluate.add_argument(
        "--victim-model",
        default=GROQ_MODELS[2],
        help="the model that plays them; another one than --model has its own free quota "
        "(default: %(default)s)",
    )
    evaluate.add_argument("--max-steps", type=int, default=AgentConfig.max_steps)
    evaluate.add_argument(
        "--out", default=DEFAULT_EVAL_DIR, help=f"folder for results (default: {DEFAULT_EVAL_DIR})"
    )
    policies = commands.add_parser("policies", help="the banks' own policies, and their search")
    steps = policies.add_subparsers(dest="step", required=True)
    steps.add_parser("fetch", help="download them from the banks' sites and check each SHA-256")
    steps.add_parser("build", help="cut them into passages and index them (gets the model once)")
    search = steps.add_parser("search", help="show the passages the agent would get")
    search.add_argument("bank")
    search.add_argument("question")
    search.add_argument("--mode", default="both", choices=["keywords", "meaning", "both"])
    steps.add_parser("eval", help="measure the search on questions with known answers")
    evidence = commands.add_parser("evidence", help="the reader of the victim's SMS")
    evidence.add_subparsers(dest="step", required=True).add_parser(
        "eval", help="measure it on made-up messages with known payments"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # so "₹" prints even when output is piped
    args = parse_args(argv)
    if args.command == "cases":
        return list_cases(args.db)
    if args.command == "eval":
        return run_eval(args)
    if args.command == "policies":
        return run_policies(args)
    if args.command == "evidence":
        return run_evidence_eval()
    try:
        model = make_llm(args.provider, args.model)
    except ConfigError as exc:
        print(f"Setup problem: {exc}", file=sys.stderr)
        return 2
    today = args.today or datetime.now(IST).date()
    store = CaseStore(args.db)
    try:
        case_id = args.case or store.create_case()
        case, history = store.load(case_id, today)
    except CaseNotFound as exc:
        print(f"Setup problem: {exc.args[0]}. See them with: python -m fraud_recovery cases")
        store.close()
        asyncio.run(model.aclose())
        return 2
    llm = LoggedLLM(model, lambda call: store.log_llm_call(case_id, call))
    print(
        BANNER.format(model=llm.model, today=format_day(today), case_line=case_line(case_id, case))
    )
    agent = Agent(llm, default_registry(), AgentConfig(max_steps=args.max_steps))
    with asyncio.Runner() as runner:
        try:
            chat(
                agent,
                case,
                runner,
                show_tools=not args.hide_tools,
                history=history,
                on_turn=lambda result: store.save_turn(case_id, case, result),
                on_command=OutboxCommands(
                    store, case_id, case, more=EvidenceCommands(store, case_id, case).commands
                ),
                on_check=HowCheck(store, case_id, case),
            )
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            runner.run(llm.aclose())
            store.close()
    print(f"Case {case_id} is saved. Continue it with: --case {case_id}")
    return 0


def case_line(case_id: str, case: Case) -> str:
    if not case.known:
        return f"New case {case_id}."
    line = f"Continuing case {case_id}: {len(case.known)} facts saved."
    dates = [value for value in case.known.values() if isinstance(value, date)]
    if dates and max(dates) > case.today:
        # Facts dated after "today" make the plan impossible: the case was made with --today.
        line += (
            f" Its dates go up to {max(dates).isoformat()}: use --today with that date or later."
        )
    return line


def list_cases(db: str) -> int:
    store = CaseStore(db)
    cases = store.list_cases()
    store.close()
    if not cases:
        print("No saved cases yet.")
    for summary in cases:
        print(
            f"{summary.id}  updated {summary.updated_at}  "
            f"{summary.facts} facts, {summary.messages} messages"
        )
    return 0


def run_eval(args: argparse.Namespace) -> int:
    try:
        scenarios = select(load_scenarios(simulated=args.simulated), args.scenario)
    except ScenarioError as exc:
        print(f"Setup problem: {exc}", file=sys.stderr)
        return 2
    if args.list:
        for scenario in scenarios:
            persona = scenario.persona
            size = f"up to {persona.max_messages}" if persona else len(scenario.victim)
            print(f"{scenario.id:30} {size} messages  {scenario.title}")
        return 0
    try:
        model = make_llm(args.provider, args.model, max_wait_s=EVAL_MAX_WAIT_S)
        victim = (
            make_llm(args.provider, args.victim_model, max_wait_s=EVAL_MAX_WAIT_S)
            if args.simulated
            else None
        )
    except ConfigError as exc:
        print(f"Setup problem: {exc}", file=sys.stderr)
        return 2
    config = AgentConfig(max_steps=args.max_steps, llm_timeout_s=EVAL_LLM_TIMEOUT_S)
    started = datetime.now(UTC)
    played = f", victims played by {victim.model}" if victim else ""
    print(f"Running {len(scenarios)} scenarios on {model.model}{played}. Made-up details only.\n")

    def report_and_save(runs: list[ScenarioRun]) -> None:
        print(run_line(runs[-1]), flush=True)
        save(
            runs,
            summarize(runs),
            model.model,
            config,
            Path(args.out),
            started,
            victim_model=victim.model if victim else None,
        )

    async def go() -> list[ScenarioRun]:
        try:
            return await run_all(
                scenarios, model, config, on_done=report_and_save, victim_llm=victim
            )
        finally:
            await model.aclose()
            if victim is not None:
                await victim.aclose()

    runs = asyncio.run(go())
    print("\n" + format_summary(summarize(runs), model.model))
    print(f"\nSaved with the full transcripts in {args.out}")
    return 0


def run_evidence_eval() -> int:
    """Both sets of made-up messages; fails if any kind, amount, date or reference is wrong."""
    failed = False
    for which in EVIDENCE_SETS:
        cases = load_evidence_cases(which)
        report = evaluate_evidence(cases)
        print("\n".join(format_evidence_report(which, cases, report)))
        failed |= report.critical_wrong > 0
    return 1 if failed else 0


def run_policies(args: argparse.Namespace) -> int:
    """The bank-policy search, for whoever runs the app: get the files, build, try, measure."""
    raw, folder = POLICY_DATA / "raw", POLICY_DATA / "index"
    if args.step == "fetch":
        results = fetch_policies(raw)
        for fetched in results:
            print(f"{fetched.policy:10} {fetched.status:8} {fetched.detail}")
        return 0 if all(fetched.status == "ok" for fetched in results) else 1
    if args.step == "build":
        chunks, missing = policy_chunks(raw)
        if missing:
            print(f"Not there, or changed: {', '.join(missing)}. Run: policies fetch")
        if not chunks:
            return 1
        index = build_index(chunks, FastEmbedder(MODEL_CACHE))
        index.save(folder)
        print(f"{len(chunks)} passages from {len(index.policies)} policies, saved in {folder}")
        return 0
    try:
        index = load_index(folder, FastEmbedder(MODEL_CACHE, offline=True))
    except (FileNotFoundError, ValueError, SearchUnavailable) as exc:
        print(f"Setup problem: {exc}. Run: policies fetch, then policies build", file=sys.stderr)
        return 2
    if args.step == "search":
        return show_search(index, args.bank, args.question, args.mode)
    for which in SETS:
        questions = load_questions(which)
        problems = check_questions(index, questions)
        for qid, problem in problems.items():
            print(f"{which}: {qid} can't be scored: {problem}")
        usable = [question for question in questions if question.id not in problems]
        if not usable:
            print(f"{which}: no question can be scored")
            continue
        for mode in ("keywords", "meaning", "both"):
            report = evaluate(index, usable, mode)
            print(
                f"{which:5} {mode:8} {len(usable)} scored  recall@{K}={report.recall:.2f}  "
                f"MRR={report.mrr:.2f}  missed: {', '.join(report.missed) or 'none'}"
            )
    return 0


def show_search(index: PolicyIndex, bank: str, question: str, mode: Mode) -> int:
    policy = load_policy_book().match(bank)
    if policy is None:
        print(f"No policy for {bank!r}. On file: {', '.join(load_policy_book().banks)}")
        return 1
    print(policy.citation)
    for rank, hit in enumerate(index.search(policy.id, question, mode=mode), start=1):
        print(f"\n{rank}. {hit.chunk.pages}  {hit.chunk.section}  (score {hit.score:.3f})")
        print(redact_contacts(hit.chunk.text).text)
    return 0
