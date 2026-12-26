"""How well the bank-policy search finds the passage that answers a question.

Each question names a bank and says what the right passage must contain (patterns that must
all match it). For each way of searching, two numbers:

- **recall@5**: the share of questions with a right passage in the first 5, the number the agent
  sees (retrieval.RESULTS). A miss means the agent can't quote the answer, however well it writes.
- **MRR** (mean reciprocal rank): 1 / the rank of the first right passage in the top 10 (0 if
  none), averaged. It rewards a right passage at 1 over one at 5, which recall@5 doesn't.

Before scoring, each question is checked against the passages themselves: one that no passage
answers is broken (wrong pattern, or the policy says nothing about it), and one that most of a
policy's passages match is too loose to measure anything. Both are reported, not scored.

The questions were written from reading the policies, so they can't be used to tune the search
and then measure it too. There are two sets: "tune" (policy_questions.toml), on which the pages,
passage size and number of results were chosen, and "check" (policy_questions_check.toml), new
topics written afterwards and only reported. A change that helps "tune" but not "check" was
tuned to the questions, not to the policies.
"""

import re
import tomllib
from dataclasses import dataclass, field
from importlib.resources import files

from fraud_recovery.bank_policies import Chunk
from fraud_recovery.retrieval import RESULTS, Mode, PolicyIndex, searchable

K = RESULTS
DEPTH = 10
TOO_LOOSE = 6  # a question that more passages of its policy match measures little


@dataclass(frozen=True)
class Question:
    id: str
    bank: str
    ask: str
    expect: tuple[re.Pattern[str], ...]

    def answered_by(self, chunk: Chunk) -> bool:
        text = " ".join(searchable(chunk).lower().split())
        return all(pattern.search(text) for pattern in self.expect)


def parse_questions(text: str) -> list[Question]:
    questions = []
    for raw in tomllib.loads(text)["question"]:
        patterns = tuple(re.compile(pattern) for pattern in raw["expect"])
        questions.append(Question(raw["id"], raw["bank"], raw["ask"], patterns))
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("duplicate question ids")
    return questions


SETS = {"tune": "policy_questions.toml", "check": "policy_questions_check.toml"}


def load_questions(which: str = "tune") -> list[Question]:
    path = files("fraud_recovery").joinpath("evals", SETS[which])
    return parse_questions(path.read_text(encoding="utf-8"))


@dataclass
class Report:
    mode: Mode
    ranks: dict[str, int | None] = field(default_factory=dict)  # question id -> rank, or None

    @property
    def recall(self) -> float:
        found = [rank for rank in self.ranks.values() if rank is not None and rank <= K]
        return len(found) / len(self.ranks) if self.ranks else 0.0

    @property
    def mrr(self) -> float:
        total = sum(1 / rank for rank in self.ranks.values() if rank is not None)
        return total / len(self.ranks) if self.ranks else 0.0

    @property
    def missed(self) -> list[str]:
        return [qid for qid, rank in self.ranks.items() if rank is None or rank > K]


def check_questions(index: PolicyIndex, questions: list[Question]) -> dict[str, str]:
    """Questions that can't measure anything, with why: id -> problem."""
    problems = {}
    for question in questions:
        mine = [chunk for chunk in index.chunks if chunk.policy == question.bank]
        if not mine:
            problems[question.id] = f"no passages for {question.bank}"
            continue
        matching = sum(question.answered_by(chunk) for chunk in mine)
        if matching == 0:
            problems[question.id] = "no passage answers it"
        elif matching > TOO_LOOSE:
            problems[question.id] = f"{matching} passages match: too loose"
    return problems


def evaluate(index: PolicyIndex, questions: list[Question], mode: Mode) -> Report:
    report = Report(mode)
    for question in questions:
        hits = index.search(question.bank, question.ask, k=DEPTH, mode=mode)
        rank = next((i for i, hit in enumerate(hits, 1) if question.answered_by(hit.chunk)), None)
        report.ranks[question.id] = rank
    return report
