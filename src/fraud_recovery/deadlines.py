"""Deadline engine: full support for RBI's 2026 rules (transactions on or after 1 Jan 2027), and
escalation support for the older rules (transactions before that date).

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

It also works out the window for escalating to the RBI Ombudsman (Ombudsman Scheme, 2026).

The older rules count their reporting windows (3 and 7 working days) by the working schedule of the
victim's home branch, which we can't know without a bank-holiday calendar. So for older cases we
compute only the bank's 90 days and the Ombudsman window; the reporting rules are explained through
rule cards instead.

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
RESOLUTION_DAYS_OLDER_RULES = 90  # 2017 circular, para 10
SHADOW_REVERSAL_DAYS = 5  # 76R, credit cards only
COMPENSATION_PAYMENT_DAYS = 5  # 76T(5)

COMPENSATION_MAX_GROSS_LOSS = Decimal(50_000)  # 76T(1)
COMPENSATION_SHARE = Decimal("0.85")  # 76T(1)
COMPENSATION_CAP = Decimal(25_000)  # 76T(1)
COMPENSATION_LAST_FRAUD_DATE = date(2027, 12, 31)  # 76U: up to one year from 1 Jan 2027

# RBI Ombudsman Scheme, 2026 (rule cards rbios2026.when_to_file and rbios2026.filing_window)
OMBUDSMAN_MIN_WAIT_DAYS = 30  # or the RBI timeline for the complaint, whichever is longer
OMBUDSMAN_FILING_DAYS = 90


class BankOutcome(StrEnum):
    """What the bank's reply to the fraud complaint said."""

    FULL_REFUND = "full_refund"
    PARTIAL_REFUND = "partial_refund"
    REJECTED = "rejected"


# Facts that only make sense once an earlier step has happened: {field: the field it needs}.
_NEEDS = {
    "bank_complaint_number": "reported_to_bank_on",
    "bank_replied_on": "reported_to_bank_on",
    "bank_outcome": "bank_replied_on",
    "compensation_received_on": "compensation_applied_on",
}
# Pairs of dates where the first can't come before the second.
_NOT_BEFORE = (
    ("bank_replied_on", "reported_to_bank_on"),
    ("compensation_received_on", "compensation_applied_on"),
)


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
    # How far the case has got. Each date is the day the step happened.
    reported_to_bank_on: date | None = None
    bank_complaint_number: str | None = Field(default=None, min_length=1, max_length=64)
    reported_to_ncrp_on: date | None = None  # cybercrime.gov.in or the 1930 helpline
    compensation_applied_on: date | None = None
    compensation_received_on: date | None = None
    bank_replied_on: date | None = None
    bank_outcome: BankOutcome | None = None
    ombudsman_filed_on: date | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.recovered_inr > self.gross_loss_inr:
            raise ValueError("the recovered amount can't be more than the loss")
        for name, when in self.event_dates().items():
            if when < self.transaction_date:
                raise ValueError(f"{name} is before the transaction date")
        for name, needed in _NEEDS.items():
            if getattr(self, name) is not None and getattr(self, needed) is None:
                raise ValueError(f"{name} needs {needed}")
        for later, earlier in _NOT_BEFORE:
            if getattr(self, later) is not None and getattr(self, earlier) is not None:
                if getattr(self, later) < getattr(self, earlier):
                    raise ValueError(f"{later} is before {earlier}")
        return self

    def event_dates(self) -> dict[str, date]:
        """The dates of the steps that have happened so far (not the transaction date)."""
        return {
            name: value
            for name, value in self
            if isinstance(value, date) and name != "transaction_date"
        }

    @property
    def net_loss_inr(self) -> Decimal:
        return self.gross_loss_inr - self.recovered_inr


class DeadlineKind(StrEnum):
    REPORT_TO_BANK = "report_to_bank"
    REPORT_TO_NCRP = "report_to_ncrp"
    BANK_RESOLUTION = "bank_resolution"
    SHADOW_REVERSAL = "shadow_reversal"
    COMPENSATION_PAYMENT = "compensation_payment"
    OMBUDSMAN_COMPLAINT = "ombudsman_complaint"


class Deadline(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: DeadlineKind
    owner: Literal["victim", "bank"]
    due: date
    latest_possible: date
    opens_on: date | None = None  # for steps that can't be taken before a certain day
    rule_ids: tuple[str, ...]


class Eligibility(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["eligible", "possible", "not_eligible"]
    reasons: tuple[str, ...]
    estimate_inr: Decimal | None
    rule_ids: tuple[str, ...] = ("rbi2026.compensation", "rbi2026.compensation_period")


def format_day(day: date) -> str:
    """Dates as people write them: 4 Apr 2027."""
    return f"{day.day} {day:%b %Y}"


def victim_deadline(start: date, days: int) -> tuple[date, date]:
    """`within days of start` for something the victim must do: (due, latest_possible)."""
    return start + timedelta(days=days - 1), start + timedelta(days=days)


def bank_deadline(start: date, days: int) -> date:
    """`within days of start` for something the bank must do: the later reading."""
    return start + timedelta(days=days)


def is_older_rules_case(facts: CaseFacts) -> bool:
    """True for transactions before 1 Jan 2027, which stay under the older (2017) rules."""
    return regime_for(facts.transaction_date) is Regime.RBI_2017


def _require_2026_regime(facts: CaseFacts) -> None:
    if is_older_rules_case(facts):
        raise ValueError("this covers transactions on or after 1 Jan 2027 (RBI 2026 rules)")


def compensation_may_apply(facts: CaseFacts) -> bool:
    """Whether the hard facts leave the compensation scheme open (reporting aside)."""
    return (
        not is_older_rules_case(facts)  # the scheme starts with frauds on 1 Jan 2027
        and facts.transaction_date <= COMPENSATION_LAST_FRAUD_DATE
        and facts.gross_loss_inr <= COMPENSATION_MAX_GROSS_LOSS
        and facts.victim_is_individual is not False
        and facts.compensation_claimed_before is not True
    )


def compute_deadlines(facts: CaseFacts) -> list[Deadline]:
    """Every legal deadline in the case that we can compute, earliest first."""
    older = is_older_rules_case(facts)
    deadlines = [] if older else _reporting_deadlines(facts)
    if facts.reported_to_bank_on is not None:
        deadlines.append(
            _bank_owned(
                DeadlineKind.BANK_RESOLUTION,
                facts.reported_to_bank_on,
                resolution_days(facts),
                (_resolution_rule(facts),),
            )
        )
        if facts.credit_card and not older:
            deadlines.append(
                _bank_owned(
                    DeadlineKind.SHADOW_REVERSAL,
                    facts.reported_to_bank_on,
                    SHADOW_REVERSAL_DAYS,
                    ("rbi2026.reversal",),
                )
            )
    if facts.compensation_applied_on is not None and not older:
        deadlines.append(
            _bank_owned(
                DeadlineKind.COMPENSATION_PAYMENT,
                facts.compensation_applied_on,
                COMPENSATION_PAYMENT_DAYS,
                ("rbi2026.compensation",),
            )
        )
    ombudsman = ombudsman_deadline(facts)
    if ombudsman is not None:
        deadlines.append(ombudsman)
    return sorted(deadlines, key=lambda d: (d.due, d.kind))


def _reporting_deadlines(facts: CaseFacts) -> list[Deadline]:
    """The victim's 5-day reporting windows under the 2026 rules."""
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
    return deadlines


def resolution_days(facts: CaseFacts) -> int:
    """How long the bank has to resolve the complaint (76Q; para 10 of the 2017 circular)."""
    if is_older_rules_case(facts):
        return RESOLUTION_DAYS_OLDER_RULES
    return RESOLUTION_DAYS_CROSS_BORDER if facts.cross_border else RESOLUTION_DAYS_DOMESTIC


def _resolution_rule(facts: CaseFacts) -> str:
    return "rbi2017.resolution_time" if is_older_rules_case(facts) else "rbi2026.resolution_time"


def ombudsman_deadline(facts: CaseFacts) -> Deadline | None:
    """When the victim may complain to the RBI Ombudsman, and by when.

    The victim must complain to the bank first. They may then go to the Ombudsman once the bank's
    time is up (30 days, or the RBI timeline if longer: 45 or 60 days, or 90 under the older
    rules), or as soon as the bank replies with less than a full refund. The Ombudsman must get
    the complaint within 90 days of the later of two dates: the end of the bank's time, or the
    bank's last reply.

    Same counting rule as for the other victim deadlines: the window opens on the later reading
    (so we never send a complaint too early) and `due` uses the earlier reading of when it closes.
    """
    reported = facts.reported_to_bank_on
    if reported is None or facts.bank_outcome is BankOutcome.FULL_REFUND:
        return None
    wait = max(OMBUDSMAN_MIN_WAIT_DAYS, resolution_days(facts))
    bank_time_ends_early = reported + timedelta(days=wait - 1)
    bank_time_ends_late = bank_deadline(reported, wait)

    opens_on = bank_time_ends_late + timedelta(days=1)
    reply = facts.bank_replied_on
    if reply is not None and facts.bank_outcome is not None:  # a reply short of a full refund
        opens_on = min(opens_on, reply)

    window_start_early = max(bank_time_ends_early, reply or bank_time_ends_early)
    window_start_late = max(bank_time_ends_late, reply or bank_time_ends_late)
    due, _ = victim_deadline(window_start_early, OMBUDSMAN_FILING_DAYS)
    _, latest = victim_deadline(window_start_late, OMBUDSMAN_FILING_DAYS)
    return Deadline(
        kind=DeadlineKind.OMBUDSMAN_COMPLAINT,
        owner="victim",
        due=due,
        latest_possible=latest,
        opens_on=opens_on,
        rule_ids=(
            "rbios2026.approach_bank_first",
            "rbios2026.when_to_file",
            "rbios2026.filing_window",
            _resolution_rule(facts),
        ),
    )


def _bank_owned(kind: DeadlineKind, start: date, days: int, rule_ids: tuple[str, ...]) -> Deadline:
    due = bank_deadline(start, days)
    return Deadline(kind=kind, owner="bank", due=due, latest_possible=due, rule_ids=rule_ids)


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
                open_points.append(f"report to {label} by {format_day(due)}")
            elif today <= latest:
                open_points.append(
                    f"report to {label} today; the window may close on {format_day(latest)}"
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
