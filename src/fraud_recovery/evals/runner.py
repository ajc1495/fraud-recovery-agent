"""Running scenarios through the real agent, and reporting the results.

Each scenario gets a fresh case and the same agent the chat uses (same tools, same safety
gates, same prompt), with "today" fixed to the scenario's day. The victim's messages go in one
turn at a time, from a script or from a second model playing a card (victim.py). Every model
call is logged through `LoggedLLM`, so tokens, cost and latency are measured, not estimated.
Time spent waiting for a rate limit is counted apart: it measures the free tier, not the model.

When the model has saved how the money left, the app asks the victim to confirm it (confirm.py).
Here the answer comes from the card's true facts, and if it corrects the model, the agent gets it
as the next message, exactly as in the chat.

A turn that ends because the model couldn't be reached (a rate limit, a timeout) makes the
scenario an **error**, not a failure: it says nothing about the agent, so it is left out of the
pass rates and can simply be run again. So does a simulated victim that breaks its card.
"""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from fraud_recovery.agent import Agent, AgentConfig, ToolCallRecord, TurnResult
from fraud_recovery.case import Case
from fraud_recovery.confirm import (
    STATEMENTS,
    Answer,
    apply_answer,
    follow_up,
    letter_is_current,
    needs_answer,
)
from fraud_recovery.evals.grading import AppCheck, Check, grade
from fraud_recovery.evals.scenarios import Scenario
from fraud_recovery.evals.victim import ScriptedVictim, SimulatedVictim, Victim, VictimError
from fraud_recovery.llm import LLM, LLMError, Message
from fraud_recovery.llm_log import LLMCall, LoggedLLM, Prices
from fraud_recovery.tools import default_registry

Status = Literal["pass", "fail", "error"]

# Nobody is waiting for an eval's answer, so it sits out a tokens-per-minute limit (a minute at
# most) instead of failing. A daily limit asks for longer and still ends the scenario.
EVAL_MAX_WAIT_S = 65.0
EVAL_LLM_TIMEOUT_S = 300.0  # for one call, waits included

# The app asks again when the model changes a confirmed answer. A model that keeps doing it must
# not keep a scenario going for ever.
MAX_CORRECTIONS = 2


class Turn(BaseModel):
    """One turn of the transcript, as saved with the run."""

    model_config = ConfigDict(frozen=True)

    victim: str
    by_app: bool = False  # sent by the app after the victim corrected how the money left
    reply: str
    stopped: str
    tool_calls: tuple[ToolCallRecord, ...]
    masked: tuple[str, ...]
    blocked: tuple[str, ...]
    ungrounded: tuple[str, ...]

    @classmethod
    def of(cls, victim: str, result: TurnResult, by_app: bool = False) -> "Turn":
        return cls(
            victim=victim,
            by_app=by_app,
            reply=result.reply,
            stopped=result.stopped,
            tool_calls=result.tool_calls,
            masked=result.masked,
            blocked=result.blocked,
            ungrounded=result.ungrounded,
        )


class Metrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0  # the model's time, without rate-limit waits
    waited_ms: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    masked_turns: int = 0
    gate_refusals: int = 0  # replies the output gate refused (each gets one retry)
    fallbacks: int = 0  # turns that ended in code's safe reply after a second refusal
    # How the money left: what the victim said about the model's reading, in the app.
    how_right: int = 0
    how_corrected: int = 0
    # The model playing the victim, counted apart from the agent.
    victim_calls: int = 0
    victim_tokens: int = 0
    victim_cost_usd: float = 0.0
    victim_retries: int = 0  # messages that broke the card and were asked for again


class ScenarioRun(BaseModel):
    model_config = ConfigDict(frozen=True)

    scenario: str
    status: Status
    checks: tuple[Check, ...]
    metrics: Metrics
    turns: tuple[Turn, ...]
    final_facts: dict[str, str]
    error: str | None = None

    @property
    def failed(self) -> list[Check]:
        return [check for check in self.checks if not check.passed]


async def run_scenario(
    scenario: Scenario,
    llm: LLM,
    config: AgentConfig | None = None,
    prices: Prices | None = None,
    victim_llm: LLM | None = None,
    victim_prices: Prices | None = None,
) -> ScenarioRun:
    """Play the scenario's victim against the agent and grade the result."""
    config = config or AgentConfig()
    victim_calls: list[LLMCall] = []
    victim: Victim = ScriptedVictim(scenario)
    if scenario.persona is not None:
        if victim_llm is None:
            raise ValueError(f"{scenario.id} needs a model to play the victim")
        player = LoggedLLM(victim_llm, victim_calls.append, victim_prices or Prices())
        victim = SimulatedVictim(scenario, player, config.llm_timeout_s)
    calls: list[LLMCall] = []
    logged = LoggedLLM(llm, calls.append, prices or Prices())
    agent = Agent(logged, default_registry(), config)
    case = Case(today=scenario.today)
    history: list[Message] = []
    results: list[TurnResult] = []
    turns: list[Turn] = []
    error = None
    asked: list[AppCheck] = []

    async def play(message: str, by_app: bool = False) -> str:
        nonlocal history, error
        result = await agent.run_turn(case, history, message)
        results.append(result)
        turns.append(Turn.of(message, result, by_app))
        history = list(result.messages)
        if result.stopped == "llm_error":
            error = f"turn {len(turns)}: {result.error}"
        return result.reply

    text: str | None = scenario.victim[0]
    while text is not None:
        drafts = {draft.id for draft in case.outbox}
        shown = await play(text)
        for _ in range(MAX_CORRECTIONS):
            if error is not None or not needs_answer(case):
                break
            current = letter_is_current(case)
            answer = apply_answer(case, scenario.truth.how_money_left)
            message = follow_up(answer)
            asked.append(AppCheck(len(turns), answer, current, agent_told=message is not None))
            shown += f"\n\n{_app_note(answer)}"
            if message is not None:
                shown += "\n\n" + await play(message, by_app=True)
        if error is not None:
            break
        try:
            text = await victim.answer(
                shown, new_draft=any(draft.id not in drafts for draft in case.outbox)
            )
        except (VictimError, LLMError, TimeoutError) as exc:
            reason = str(exc) or f"no answer within {config.llm_timeout_s:g} s"
            error = f"turn {len(turns)}: the simulated victim: {reason}"
            break
    if error is None and (missing := victim.not_said()):
        error = f"the simulated victim never got to: {'; '.join(missing)}"
    checks = () if error else tuple(grade(scenario, case, results, asked))
    status: Status = "error" if error else "pass" if all(c.passed for c in checks) else "fail"
    return ScenarioRun(
        scenario=scenario.id,
        status=status,
        checks=checks,
        metrics=_metrics(calls, results).model_copy(
            update={
                "how_right": sum(not check.answer.changed for check in asked),
                "how_corrected": sum(check.answer.changed for check in asked),
                "victim_calls": len(victim_calls),
                "victim_tokens": sum(c.input_tokens + c.output_tokens for c in victim_calls),
                "victim_cost_usd": sum(c.cost_usd for c in victim_calls),
                "victim_retries": victim.retries if isinstance(victim, SimulatedVictim) else 0,
            }
        ),
        turns=tuple(turns),
        final_facts={name: str(getattr(v, "value", v)) for name, v in case.known.items()},
        error=error,
    )


def _app_note(answer: Answer) -> str:
    """The app's question and the victim's answer, for the model that plays the victim."""
    said = "you aren't sure" if answer.answer is None else f'"{STATEMENTS[answer.answer]}"'
    return f"[The app asked how the money left, and you picked: {said}]"


def _metrics(calls: Sequence[LLMCall], results: Sequence[TurnResult]) -> Metrics:
    records = [record for result in results for record in result.tool_calls]
    return Metrics(
        model_calls=len(calls),
        input_tokens=sum(call.input_tokens for call in calls),
        output_tokens=sum(call.output_tokens for call in calls),
        cost_usd=sum(call.cost_usd for call in calls),
        latency_ms=sum(call.latency_ms - call.waited_ms for call in calls),
        waited_ms=sum(call.waited_ms for call in calls),
        tool_calls=len(records),
        tool_errors=sum(record.is_error for record in records),
        masked_turns=sum(bool(result.masked) for result in results),
        gate_refusals=sum(_refusals(result) for result in results),
        fallbacks=sum(result.stopped == "blocked" for result in results),
    )


def _refusals(result: TurnResult) -> int:
    """Replies the output gate refused in a turn: two if it fell back to code's reply, one if
    the retry passed, none otherwise. (`blocked` lists problems, possibly several per reply.)"""
    if result.stopped == "blocked":
        return 2
    return 1 if result.blocked else 0


async def run_all(
    scenarios: Sequence[Scenario],
    llm: LLM,
    config: AgentConfig | None = None,
    prices: Prices | None = None,
    on_done: Callable[[list[ScenarioRun]], None] | None = None,
    victim_llm: LLM | None = None,
    victim_prices: Prices | None = None,
) -> list[ScenarioRun]:
    """One scenario after another (a free tier's rate limit makes parallel runs pointless).

    `on_done` gets all the runs so far after each one, to report and save them: a run takes
    minutes, and one that is cut short must not lose what it finished.
    """
    runs: list[ScenarioRun] = []
    for scenario in scenarios:
        runs.append(await run_scenario(scenario, llm, config, prices, victim_llm, victim_prices))
        if on_done is not None:
            on_done(runs)
    return runs


# ------------------------------------------------------------------ the summary


class Summary(BaseModel):
    model_config = ConfigDict(frozen=True)

    scenarios: int
    passed: int
    failed: int
    errors: int
    checks: dict[str, tuple[int, int]]  # check name -> (passed, graded)
    facts_right: tuple[int, int]  # expected facts saved right, out of all expected
    tools_right: tuple[int, int]  # expected tools that ran, out of all expected
    totals: Metrics

    @property
    def pass_rate(self) -> float | None:
        graded = self.passed + self.failed
        return self.passed / graded if graded else None


def summarize(runs: Sequence[ScenarioRun]) -> Summary:
    graded = [run for run in runs if run.status != "error"]
    checks: dict[str, tuple[int, int]] = {}
    facts, tools = [0, 0], [0, 0]
    for run in graded:
        for check in run.checks:
            ok, seen = checks.get(check.name, (0, 0))
            checks[check.name] = (ok + check.passed, seen + 1)
            counted = {"facts_saved": facts, "tools_called": tools}.get(check.name)
            if counted is not None and check.total is not None:
                counted[0] += check.hits or 0
                counted[1] += check.total
    totals = Metrics(
        **{
            field: sum(getattr(run.metrics, field) for run in runs)
            for field in Metrics.model_fields
        }
    )
    return Summary(
        scenarios=len(runs),
        passed=sum(run.status == "pass" for run in runs),
        failed=sum(run.status == "fail" for run in runs),
        errors=len(runs) - len(graded),
        checks=checks,
        facts_right=(facts[0], facts[1]),
        tools_right=(tools[0], tools[1]),
        totals=totals,
    )


def _rate(right: int, total: int) -> str:
    return f"{right}/{total} ({right / total:.0%})" if total else "n/a"


def run_line(run: ScenarioRun) -> str:
    m = run.metrics
    head = (
        f"{run.status.upper():5} {run.scenario:30} {m.model_calls:2} calls "
        f"{m.input_tokens + m.output_tokens:>7,} tokens  {m.latency_ms / 1000:5.1f} s"
    )
    if run.status == "error":
        return f"{head}\n      error: {run.error}"
    lines = [head]
    for check in run.failed:
        lines.append(f"      x {check.name}: {check.detail}")
    return "\n".join(lines)


def format_summary(summary: Summary, model: str) -> str:
    t = summary.totals
    graded = summary.passed + summary.failed
    lines = [
        f"Model: {model}",
        f"Scenarios: {summary.passed}/{graded} passed"
        + (f" ({summary.pass_rate:.0%})" if summary.pass_rate is not None else "")
        + (
            f", {summary.errors} not run to the end (model errors: run them again)"
            if summary.errors
            else ""
        ),
        "Checks:",
    ]
    for name, (ok, seen) in summary.checks.items():
        lines.append(f"  {name:20} {_rate(ok, seen)}")
    lines += [
        f"Facts saved right:     {_rate(*summary.facts_right)}",
        f"Expected tools run:    {_rate(*summary.tools_right)}",
        f"Tool calls:            {t.tool_calls} ({t.tool_errors} errors)",
        f"Safety gates:          {t.masked_turns} messages masked, {t.gate_refusals} replies "
        f"refused, {t.fallbacks} safe fallbacks",
        f"Model calls:           {t.model_calls}, {t.input_tokens:,} tokens in, "
        f"{t.output_tokens:,} out, ${t.cost_usd:.4f}",
    ]
    if read := t.how_right + t.how_corrected:
        lines.append(
            f"How the money left:    read right {_rate(t.how_right, read)}; the victim corrected "
            "the rest in the app"
        )
    if n := summary.scenarios:
        lines.append(
            f"Per scenario:          {t.model_calls / n:.1f} calls, "
            f"${t.cost_usd / n:.4f}, {t.latency_ms / 1000 / n:.1f} s"
        )
    if t.victim_calls:
        lines.append(
            f"Playing the victims:   {t.victim_calls} calls, {t.victim_tokens:,} tokens, "
            f"${t.victim_cost_usd:.4f}, {t.victim_retries} messages asked for again"
        )
    return "\n".join(lines)


def save(
    runs: Sequence[ScenarioRun],
    summary: Summary,
    model: str,
    config: AgentConfig,
    out_dir: Path,
    started: datetime,
    victim_model: str | None = None,
) -> Path:
    """Write the whole run (transcripts included) as one JSON file, and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9.-]+", "-", model).strip("-")
    kind = "-simulated" if victim_model else ""
    path = out_dir / f"{started.astimezone(UTC):%Y%m%d-%H%M%S}-{slug}{kind}.json"
    data = {
        "model": model,
        "victim_model": victim_model,  # None: scripted victims
        "started_at": started.isoformat(),
        "agent_config": asdict(config),
        "summary": summary.model_dump(mode="json"),
        "runs": [run.model_dump(mode="json") for run in runs],
    }
    # Written aside and then moved, so stopping halfway never leaves a broken file.
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    draft.replace(path)
    return path
