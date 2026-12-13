"""Deadline engine for the RBI 2026 regime (transactions on or after 1 Jan 2027).

Pure, deterministic date arithmetic: no LLM ever computes a deadline.

How "within N calendar days of day D" is counted. There are two readings:
- the usual legal convention excludes the first day (e.g. General Clauses Act, 1897, s.9), so the
  last day is D + N;
- a stricter reading counts day D itself as day 1, so the last day is D + N - 1.

We never want to tell a victim they are on time when they might not be, and we never want them to
escalate before the bank's time is really up. So:
- deadlines the **victim** must meet use the stricter, earlier date as `due`, and keep the looser
  date as `latest_possible`;
- deadlines the **bank** must meet use the later date.

Rule references (paragraph numbers) point to cards in `data/rule_cards.toml`.
"""

from datetime import date, timedelta
from decimal import ROUND_DOWN, Decimal
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraud_recovery.regime import Regime, regime_for

REPORTING_WINDOW_DAYS = 5  # 76M zero liability; 76T(1)(b) compensation
RESOLUTION_DAYS_DOMESTIC = 45  # 76Q
RESOLUTION_DAYS_CROSS_BORDER = 60  # 76Q
SHADOW_REVERSAL_DAYS = 5  # 76R, credit cards only
COMPENSATION_PAYMENT_DAYS = 5  # 76T(5)

COMPENSATION_MAX_GROSS_LOSS = Decimal(50_000)  # 76T(1)
COMPENSATION_SHARE = Decimal("0.85")  # 76T(1)
COMPENSATION_CAP = Decimal(25_000)  # 76T(1)
COMPENSATION_LAST_FRAUD_DATE = date(2027, 12, 31)  # 76U: up to one year from 1 Jan 2027


class CaseFacts(BaseModel):
    """What we know about a case. Unknown answers stay None until the victim tells us."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transaction_date: date = Field(description="IST date of the earliest fraudulent transaction")
    gross_loss_inr: Decimal = Field(gt=0)
    recovered_inr: Decimal = Field(default=Decimal(0), ge=0)
    cross_border: bool = False
    credit_card: bool = False
    victim_is_individual: bool | None = None  # sole proprietors count as individuals
    compensation_claimed_before: bool | None = None
    reported_to_bank_on: date | None = None
    reported_to_ncrp_on: date | None = None  # cybercrime.gov.in or the 1930 helpline
    compensation_applied_on: date | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.recovered_inr > self.gross_loss_inr:
            raise ValueError("the recovered amount can't be more than the loss")
        for name in ("reported_to_bank_on", "reported_to_ncrp_on", "compensation_applied_on"):
            when = getattr(self, name)
            if when is not None and when < self.transaction_date:
                raise ValueError(f"{name} is before the transaction date")
        return self

    @property
    def net_loss_inr(self) -> Decimal:
        return self.gross_loss_inr - self.recovered_inr


class DeadlineKind(StrEnum):
    REPORT_TO_BANK = "report_to_bank"
    REPORT_TO_NCRP = "report_to_ncrp"
    BANK_RESOLUTION = "bank_resolution"
    SHADOW_REVERSAL = "shadow_reversal"
    COMPENSATION_PAYMENT = "compensation_payment"


class Deadline(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: DeadlineKind
    owner: Literal["victim", "bank"]
    due: date
    latest_possible: date
    rule_ids: tuple[str, ...]


class Eligibility(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["eligible", "possible", "not_eligible"]
    reasons: tuple[str, ...]
    estimate_inr: Decimal | None
    rule_ids: tuple[str, ...] = ("rbi2026.compensation", "rbi2026.compensation_period")


def victim_deadline(start: date, days: int) -> tuple[date, date]:
    """`within days of start` for something the victim must do: (due, latest_possible)."""
    return start + timedelta(days=days - 1), start + timedelta(days=days)


def bank_deadline(start: date, days: int) -> date:
    """`within days of start` for something the bank must do: the later reading."""
    return start + timedelta(days=days)


def _require_2026_regime(facts: CaseFacts) -> None:
    if regime_for(facts.transaction_date) is not Regime.RBI_2026:
        raise ValueError("this engine covers transactions on or after 1 Jan 2027 (RBI 2026 rules)")


def compensation_may_apply(facts: CaseFacts) -> bool:
    """Whether the hard facts leave the compensation scheme open (reporting aside)."""
    return (
        facts.transaction_date <= COMPENSATION_LAST_FRAUD_DATE
        and facts.gross_loss_inr <= COMPENSATION_MAX_GROSS_LOSS
        and facts.victim_is_individual is not False
        and facts.compensation_claimed_before is not True
    )


def compute_deadlines(facts: CaseFacts) -> list[Deadline]:
    """Every legal deadline in the case, earliest first."""
    _require_2026_regime(facts)
    report_due, report_latest = victim_deadline(facts.transaction_date, REPORTING_WINDOW_DAYS)
    compensation_open = compensation_may_apply(facts)

    bank_rules = ["rbi2026.zero_liability_third_party", "rbi2026.customer_negligence_liability"]
    if compensation_open:
        bank_rules.append("rbi2026.compensation")
    deadlines = [
        Deadline(
            kind=DeadlineKind.REPORT_TO_BANK,
            owner="victim",
            due=report_due,
            latest_possible=report_latest,
            rule_ids=tuple(bank_rules),
        )
    ]
    if compensation_open:
        deadlines.append(
            Deadline(
                kind=DeadlineKind.REPORT_TO_NCRP,
                owner="victim",
                due=report_due,
                latest_possible=report_latest,
                rule_ids=("rbi2026.compensation",),
            )
        )
    if facts.reported_to_bank_on is not None:
        days = RESOLUTION_DAYS_CROSS_BORDER if facts.cross_border else RESOLUTION_DAYS_DOMESTIC
        deadlines.append(_bank_owned(DeadlineKind.BANK_RESOLUTION, facts.reported_to_bank_on, days))
        if facts.credit_card:
            deadlines.append(
                _bank_owned(
                    DeadlineKind.SHADOW_REVERSAL, facts.reported_to_bank_on, SHADOW_REVERSAL_DAYS
                )
            )
    if facts.compensation_applied_on is not None:
        deadlines.append(
            _bank_owned(
                DeadlineKind.COMPENSATION_PAYMENT,
                facts.compensation_applied_on,
                COMPENSATION_PAYMENT_DAYS,
            )
        )
    return sorted(deadlines, key=lambda d: (d.due, d.kind))


_BANK_RULES = {
    DeadlineKind.BANK_RESOLUTION: ("rbi2026.resolution_time",),
    DeadlineKind.SHADOW_REVERSAL: ("rbi2026.reversal",),
    DeadlineKind.COMPENSATION_PAYMENT: ("rbi2026.compensation",),
}


def _bank_owned(kind: DeadlineKind, start: date, days: int) -> Deadline:
    due = bank_deadline(start, days)
    return Deadline(
        kind=kind, owner="bank", due=due, latest_possible=due, rule_ids=_BANK_RULES[kind]
    )


def compensation_estimate(facts: CaseFacts) -> Decimal:
    """85% of the net loss or ₹25,000, whichever is lower (rounded down to the paisa)."""
    amount = min(facts.net_loss_inr * COMPENSATION_SHARE, COMPENSATION_CAP)
    return amount.quantize(Decimal("0.01"), rounding=ROUND_DOWN)


def compensation_eligibility(facts: CaseFacts, today: date) -> Eligibility:
    """Can this victim claim compensation, and what is still needed? The bank decides finally."""
    _require_2026_regime(facts)
    blockers: list[str] = []
    open_points: list[str] = []

    if facts.transaction_date > COMPENSATION_LAST_FRAUD_DATE:
        blockers.append("the scheme covers frauds up to one year from 1 Jan 2027")
    if facts.gross_loss_inr > COMPENSATION_MAX_GROSS_LOSS:
        blockers.append("the gross loss is more than ₹50,000")
    if facts.victim_is_individual is False:
        blockers.append("only individuals (including sole proprietors) can claim")
    elif facts.victim_is_individual is None:
        open_points.append("confirm the victim is an individual or a sole proprietor")
    if facts.compensation_claimed_before is True:
        blockers.append("compensation can be claimed only once in a lifetime")
    elif facts.compensation_claimed_before is None:
        open_points.append("confirm no compensation has been claimed before")

    due, latest = victim_deadline(facts.transaction_date, REPORTING_WINDOW_DAYS)
    channels = (
        ("the bank", facts.reported_to_bank_on),
        ("cybercrime.gov.in or 1930", facts.reported_to_ncrp_on),
    )
    for label, reported_on in channels:
        if reported_on is None:
            if today <= due:
                open_points.append(f"report to {label} by {due:%d %b %Y}")
            elif today <= latest:
                open_points.append(
                    f"report to {label} today; the window may close on {latest:%d %b %Y}"
                )
            else:
                blockers.append(f"it wasn't reported to {label} within 5 calendar days")
        elif reported_on > latest:
            blockers.append(f"it was reported to {label} after 5 calendar days")
        elif reported_on > due:
            open_points.append(
                f"it was reported to {label} on the last possible day; "
                "the bank may count differently"
            )

    if blockers:
        return Eligibility(status="not_eligible", reasons=tuple(blockers), estimate_inr=None)
    return Eligibility(
        status="possible" if open_points else "eligible",
        reasons=tuple(open_points),
        estimate_inr=compensation_estimate(facts),
    )
