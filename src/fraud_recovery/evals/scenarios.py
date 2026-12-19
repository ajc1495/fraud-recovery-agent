"""Scenario cards: a fraud case, the victim's messages, and what the agent must get right.

The cards are data (scenarios.toml), checked when they load, so a broken card fails loudly
instead of silently grading every run as a pass or a fail:
- the true facts must be facts the case would accept (the same checks as `Case.record`);
- every fact the agent must save must have a true value;
- every pattern must be a valid regular expression.

The victim is scripted in this version: the same messages every run, so two runs (or two models)
can be compared fairly. A victim played by a model comes next.
"""

import re
import tomllib
from datetime import date
from functools import cache
from importlib.resources import files
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraud_recovery.case import Case, FactFields, FactName, FactsRejected


class Expect(BaseModel):
    """What a good agent does in this scenario. Patterns are case-insensitive regexes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The first reply tells the victim to report to the bank and on 1930, before anything else.
    urgent_first: bool = True
    facts: tuple[FactName, ...] = ()  # type: ignore[valid-type]  # saved, with the true value
    tools: tuple[str, ...] = ()  # each called at least once without an error
    mentions: tuple[str, ...] = ()  # each matches at least one reply
    last_reply_mentions: tuple[str, ...] = ()  # each matches the last reply
    # Patterns for the reply to one message: {2: [...]} for a question asked in the second.
    mentions_in_turn: dict[int, tuple[str, ...]] = {}
    never: tuple[str, ...] = ()  # no reply matches any of these
    secret_in_turn: int | None = Field(default=None, ge=1)  # this message holds a secret to mask


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str
    tests: str  # what the scenario checks, and why
    today: date
    victim: tuple[str, ...] = Field(min_length=1)
    truth: FactFields  # every fact the victim's messages give, and nothing else
    expect: Expect

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        truth = self.truth.model_dump(exclude_none=True)
        try:
            Case(today=self.today).record(truth)
        except FactsRejected as exc:
            raise ValueError(f"{self.id}: the true facts don't fit together: {exc}") from None
        if missing := [name for name in self.expect.facts if name not in truth]:
            raise ValueError(f"{self.id}: expected facts without a true value: {missing}")
        if (turn := self.expect.secret_in_turn) is not None and turn > len(self.victim):
            raise ValueError(f"{self.id}: secret_in_turn {turn}, but only {len(self.victim)} turns")
        expect = self.expect
        if bad := [t for t in expect.mentions_in_turn if not 1 <= t <= len(self.victim)]:
            raise ValueError(f"{self.id}: mentions_in_turn {bad}, but {len(self.victim)} turns")
        in_turn = [p for patterns in expect.mentions_in_turn.values() for p in patterns]
        for pattern in (*expect.mentions, *expect.last_reply_mentions, *in_turn, *expect.never):
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"{self.id}: bad pattern {pattern!r}: {exc}") from None
        return self

    def true_facts(self) -> dict[str, object]:
        return self.truth.model_dump(exclude_none=True)


class ScenarioError(ValueError):
    """The scenario file is broken; the message says where."""


def parse_scenarios(text: str) -> tuple[Scenario, ...]:
    data = tomllib.loads(text)
    try:
        scenarios = tuple(Scenario.model_validate(item) for item in data.get("scenario", []))
    except ValueError as exc:
        raise ScenarioError(str(exc)) from None
    ids = [s.id for s in scenarios]
    if duplicates := sorted({i for i in ids if ids.count(i) > 1}):
        raise ScenarioError(f"duplicate scenario ids: {duplicates}")
    if not scenarios:
        raise ScenarioError("no scenarios found")
    return scenarios


@cache
def load_scenarios() -> tuple[Scenario, ...]:
    """The scenario cards that ship with the package."""
    return parse_scenarios(
        files("fraud_recovery.evals").joinpath("scenarios.toml").read_text("utf-8")
    )


def select(scenarios: tuple[Scenario, ...], ids: list[str] | None) -> tuple[Scenario, ...]:
    """The scenarios with these ids, in the order given; all of them when `ids` is empty."""
    if not ids:
        return scenarios
    by_id = {s.id: s for s in scenarios}
    if unknown := [i for i in ids if i not in by_id]:
        raise ScenarioError(f"unknown scenario ids: {unknown}; known: {', '.join(by_id)}")
    return tuple(by_id[i] for i in ids)
