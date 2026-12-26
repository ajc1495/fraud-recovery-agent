"""How well the evidence reader reads payments from SMS: each value right, missing or WRONG.

Each case is a made-up message with the payments a careful person reads in it. For each field of
each payment, one of three:

- **right**: the value expected, or nothing where the message says nothing;
- **missing**: nothing, where a value was expected. The victim is told and asked, so it costs
  time, not money;
- **wrong**: a different value, or a value the message doesn't give. This is what can cost a
  victim money: a wrong amount in their complaint, a wrong reference given to 1930.

The bar: no wrong kind, amount, date or reference, in either set (`CRITICAL`). A wrong value is a
bug whichever set shows it. Missing values are a measure, and they are where the two sets
differ: "tune" (evidence_sms.toml) holds the messages the rules were written from, "check"
(evidence_sms_check.toml) was written afterwards, in other shapes, and is only reported. A rule
added to make a "check" message read is tuning to the test, so it isn't done.
"""

import tomllib
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, time
from decimal import Decimal
from importlib.resources import files
from typing import Any

from fraud_recovery.evidence import Payment, clean, read_payments, sms_messages

TODAY = date(2027, 1, 4)  # the sets' messages are from before this day
FIELDS = (
    "kind",
    "amount",
    "on",
    "at",
    "reference",
    "rail",
    "account",
    "other_upi",
    "other_account",
    "card",
    "credit_card",
    "app_id",
    "otp_message",
)
CRITICAL = ("kind", "amount", "on", "reference")
SETS = {"tune": "evidence_sms.toml", "check": "evidence_sms_check.toml"}


@dataclass(frozen=True)
class Case:
    id: str
    text: str
    payments: tuple[dict[str, Any], ...]  # the expected values, by field; absent: none


def parse_cases(text: str) -> list[Case]:
    cases = []
    for raw in tomllib.loads(text)["sms"]:
        expected = []
        for payment in raw["payment"]:
            unknown = payment.keys() - set(FIELDS)
            if unknown:
                raise ValueError(f"{raw['id']}: unknown fields {sorted(unknown)}")
            expected.append({name: _typed(name, value) for name, value in payment.items()})
        cases.append(Case(raw["id"], raw["text"], tuple(expected)))
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("duplicate case ids")
    return cases


def load_cases(which: str = "tune") -> list[Case]:
    path = files("fraud_recovery").joinpath("evals", SETS[which])
    return parse_cases(path.read_text(encoding="utf-8"))


def _typed(name: str, value: Any) -> Any:
    if name == "amount":
        return Decimal(value)
    if name == "at":
        return time.fromisoformat(value)
    return value


@dataclass
class Report:
    right: Counter[str] = field(default_factory=Counter)
    missing: Counter[str] = field(default_factory=Counter)
    wrong: Counter[str] = field(default_factory=Counter)
    problems: list[str] = field(default_factory=list)  # "case: field expected x, read y"

    @property
    def critical_wrong(self) -> int:
        return sum(self.wrong[name] for name in CRITICAL)


def read_case(case: Case) -> list[Payment]:
    return read_payments(sms_messages(clean(case.text)), TODAY)


def evaluate(cases: list[Case]) -> Report:
    report = Report()
    for case in cases:
        found = read_case(case)
        if len(found) != len(case.payments):
            report.problems.append(
                f"{case.id}: {len(case.payments)} payment(s) expected, {len(found)} read"
            )
        empty = Payment()
        for n in range(max(len(found), len(case.payments))):
            expected = case.payments[n] if n < len(case.payments) else {}
            payment = found[n] if n < len(found) else empty
            for name in FIELDS:
                want = expected.get(name, getattr(empty, name))
                got = getattr(payment, name)
                if got == want:
                    report.right[name] += 1
                    continue
                if got == getattr(empty, name):
                    report.missing[name] += 1
                    kind = "missing"
                else:
                    report.wrong[name] += 1
                    kind = "WRONG"
                report.problems.append(
                    f"{case.id}[{n}]: {name} {kind}: expected {_show(want)}, read {_show(got)}"
                )
    return report


def _show(value: Any) -> str:
    return "nothing" if value is None else str(value)


def format_report(which: str, cases: list[Case], report: Report) -> list[str]:
    lines = [f"{which}: {len(cases)} messages"]
    lines.append(f"  {'field':<14}{'right':>7}{'missing':>9}{'WRONG':>7}")
    for name in FIELDS:
        mark = "  (critical)" if name in CRITICAL else ""
        lines.append(
            f"  {name:<14}{report.right[name]:>7}{report.missing[name]:>9}"
            f"{report.wrong[name]:>7}{mark}"
        )
    verdict = "PASS" if report.critical_wrong == 0 else "FAIL"
    lines.append(f"  wrong critical values: {report.critical_wrong} ({verdict})")
    lines += [f"  - {problem}" for problem in report.problems]
    return lines
