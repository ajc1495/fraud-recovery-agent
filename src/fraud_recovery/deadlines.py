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
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from fraud_recovery.regime import Regime, crosses_rule_change, regime_for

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
# 76U counts that year from "the effective date of these Directions", a date the text never
# states. Our reading is 1 Jan 2027, when they start to apply (para 3(2)). Counted from the date
# of issue (24 Jun 2026) instead, the scheme would cover frauds only up to 23 Jun 2027, so later
# frauds get "ask the bank", never a confident "eligible".
COMPENSATION_SURELY_COVERS_UNTIL = date(2027, 6, 23)

# RBI Ombudsman Scheme, 2026 (rule cards rbios2026.when_to_file and rbios2026.filing_window)
OMBUDSMAN_MIN_WAIT_DAYS = 30  # or the RBI timeline for the complaint, whichever is longer
OMBUDSMAN_FILING_DAYS = 90


class BankOutcome(StrEnum):
    """What the bank's reply to the fraud complaint said."""

    FULL_REFUND = "full_refund"
    PARTIAL_REFUND = "partial_refund"
    REJECTED = "rejected"


# Whether RBI's liability rules apply depends on how the money left. The 2026 Directions cover a
# "fraudulent EBT": one a third party makes with credentials obtained from the customer by fraud,
# one the customer makes "under coercion or duress", and any unauthorised one (paras 4(15A),
# 4(26B)). The 2017 circular covers only unauthorised transactions (para 2). Neither covers a
# payment the victim chose to make because of a lie: our reading, as the texts don't mention it.
# (The docstring is short on purpose: the model sees it in the record_facts schema.)
class MoneyLeft(StrEnum):
    """How the money left the victim's account."""

    TAKEN_WITHOUT_VICTIM = "taken_without_victim"  # the victim neither made it nor gave a code
    CREDENTIALS_TRICKED = "credentials_tricked"  # made by someone else with a code they gave
    PAID_UNDER_THREAT = "paid_under_threat"  # the victim paid because of threats
    PAID_AFTER_DECEPTION = "paid_after_deception"  # the victim chose to pay because of a lie


# Amounts in rupees, to the paisa. The cap (just under ₹1,000 crore) only stops absurd values: a
# model once could save ₹1e30, which went straight into the letter the victim sends.
Rupees = Annotated[Decimal, Field(max_digits=12, decimal_places=2)]


def _one_line(text: str) -> str:
    """Text that goes into a letter as written, such as a complaint number: one printable line."""
    text = text.strip()
    if not text:
        raise ValueError("can't be blank")
    if not text.isprintable():  # line breaks, tabs and control characters
        raise ValueError("must be one line, without line breaks")
    return text


ComplaintNumber = Annotated[str, Field(min_length=1, max_length=64), AfterValidator(_one_line)]


# Facts that only make sense once an earlier step has happened: {field: the field it needs}.
_NEEDS = {
    "bank_complaint_number": "reported_to_bank_on",
    "bank_replied_on": "reported_to_bank_on",
    "bank_outcome": "bank_replied_on",
    "compensation_received_on": "compensation_applied_on",
}
_TRANSACTION_DATES = ("transaction_date", "last_transaction_date")
# Pairs of dates where the first can't come before the second.
_NOT_BEFORE = (
    ("bank_replied_on", "reported_to_bank_on"),
    ("compensation_received_on", "compensation_applied_on"),
)


class CaseFacts(BaseModel):
    """What we know about a case. Unknown answers stay None until the victim tells us."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transaction_date: date = Field(description="IST date of the earliest fraudulent transaction")
    # A fraud over several days: the last payment's date (None: all on one day). Deadlines count
    # from the first payment, the safe choice; a window is "missed" only once the last one's is.
    last_transaction_date: date | None = None
    gross_loss_inr: Rupees = Field(gt=0)
    recovered_inr: Rupees = Field(default=Decimal(0), ge=0)
    cross_border: bool = False
    credit_card: bool = False
    victim_is_individual: bool | None = None  # sole proprietors count as individuals
    compensation_claimed_before: bool | None = None
    how_money_left: MoneyLeft | None = None  # None: not known yet, so ask
    # How far the case has got. Each date is the day the step happened.
    reported_to_bank_on: date | None = None
    bank_complaint_number: ComplaintNumber | None = None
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
        if self.final_transaction_date < self.transaction_date:
            raise ValueError("last_transaction_date is before the transaction date")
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
        """The dates of the steps that have happened so far (not the transaction dates).

        A step can come before the last payment: a victim who reported on day 1 may still lose
        money on day 3, and that loss is the bank's.
        """
        return {
            name: value
            for name, value in self
            if isinstance(value, date) and name not in _TRANSACTION_DATES
        }

    @property
    def final_transaction_date(self) -> date:
        """The day of the last fraudulent transaction (the first, for a fraud on one day)."""
        return self.last_transaction_date or self.transaction_date

    @property
    def over_several_days(self) -> bool:
        return self.final_transaction_date > self.transaction_date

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
    # Some payments may not count (a fraud over several days), so the estimate is an upper bound.
    partial: bool = False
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


def later_payments_under_new_rules(facts: CaseFacts) -> bool:
    """A fraud that began before 1 Jan 2027 and went on after it. The plan follows the older rules
    (those of the first payment) and says that the later payments fall under the 2026 rules."""
    return crosses_rule_change(facts.transaction_date, facts.last_transaction_date)


class ReportingWindow(StrEnum):
    """Where a report on a given day falls against the 5 calendar days (76M, 76T(1)(b))."""

    OPEN = "open"  # within 5 days of the first payment, so of every payment
    LATER_ONLY = "later_only"  # past the first payment's 5 days, not the last one's
    CLOSED = "closed"  # past the last payment's 5 days


def reporting_window(facts: CaseFacts, day: date) -> ReportingWindow:
    """Whether a report made on `day` is within the 5 calendar days, on the looser reading.

    76M counts the 5 days "from the date of its occurrence", for each transaction. We know only
    the first and the last payment, so between their windows some payments may still count.
    (76T(1)(b) says the same in the singular for "the fraudulent EBT(s)", so a bank may count a
    claim's 5 days from the first payment: the compensation check says so.)
    """
    if day <= victim_deadline(facts.transaction_date, REPORTING_WINDOW_DAYS)[1]:
        return ReportingWindow.OPEN
    if day <= victim_deadline(facts.final_transaction_date, REPORTING_WINDOW_DAYS)[1]:
        return ReportingWindow.LATER_ONLY
    return ReportingWindow.CLOSED


def _require_2026_regime(facts: CaseFacts) -> None:
    if is_older_rules_case(facts):
        raise ValueError("this covers transactions on or after 1 Jan 2027 (RBI 2026 rules)")


def liability_rules_cover(facts: CaseFacts) -> bool | None:
    """Whether RBI's customer-liability rules cover the loss; None while how_money_left is unknown.

    While it's unknown, the plan assumes they do (the common case), and the case file tells the
    model to ask before saying the bank must refund.
    """
    return rules_cover(facts.how_money_left, older=is_older_rules_case(facts))


def rules_cover(how: MoneyLeft | None, older: bool | None) -> bool | None:
    """The same, from the answer and the rules (older: None while the date is unknown)."""
    match how:
        case None:
            return None
        case MoneyLeft.TAKEN_WITHOUT_VICTIM | MoneyLeft.CREDENTIALS_TRICKED:
            return True
        case MoneyLeft.PAID_UNDER_THREAT:  # 2026: para 4(15A); 2017: only unauthorised ones
            return None if older is None else not older
        case MoneyLeft.PAID_AFTER_DECEPTION:
            return False


def third_party_zero_liability_may_apply(facts: CaseFacts) -> bool:
    """Whether the zero liability for a third-party breach reported within 5 days can apply.

    Para 76M (2026) is for an *unauthorised* fraudulent EBT. A payment the victim made under threat
    is a fraudulent EBT (para 4(15A)) but one they authorised, and a code they gave away is
    negligence (para 4(20C)), so it fits only a payment taken without them, or one we can't tell
    yet. Seen in a live test: a "digital arrest" victim was told they'd get it all back.
    """
    return facts.how_money_left in (None, MoneyLeft.TAKEN_WITHOUT_VICTIM)


def compensation_may_apply(facts: CaseFacts) -> bool:
    """Whether the hard facts leave the compensation scheme open (reporting aside)."""
    return (
        not is_older_rules_case(facts)  # the scheme starts with frauds on 1 Jan 2027
        and liability_rules_cover(facts) is not False
        and facts.transaction_date <= COMPENSATION_LAST_FRAUD_DATE
        and facts.gross_loss_inr <= COMPENSATION_MAX_GROSS_LOSS
        and facts.victim_is_individual is not False
        and facts.compensation_claimed_before is not True
    )


def compute_deadlines(facts: CaseFacts) -> list[Deadline]:
    """Every legal deadline in the case that we can compute, earliest first."""
    older = is_older_rules_case(facts)
    if liability_rules_cover(facts) is False:
        # Without the liability rules there are no reporting windows, no RBI deadline for the
        # bank and no reversal; the Ombudsman route (after 30 days) is still open.
        ombudsman = ombudsman_deadline(facts)
        return [ombudsman] if ombudsman is not None else []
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
    zero_liability = third_party_zero_liability_may_apply(facts)
    compensation_open = compensation_may_apply(facts)
    if not (zero_liability or compensation_open):
        return []  # no 5-day window applies to this payment (reporting at once still helps)

    bank_rules = ["rbi2026.zero_liability_third_party"] if zero_liability else []
    bank_rules.append("rbi2026.customer_negligence_liability")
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
    covered = liability_rules_cover(facts) is not False
    waits = [_ombudsman_wait(facts, older=is_older_rules_case(facts))]
    newer_rules_cover = later_payments_under_new_rules(facts) and (
        rules_cover(facts.how_money_left, older=False) is not False
    )
    if later_payments_under_new_rules(facts):
        # Payments under both rule sets: the bank's time differs (90 days or 45/60), so the window
        # opens after the longer one (never too early) and `due` counts from the shorter one
        # (never a date after the real one).
        waits.append(_ombudsman_wait(facts, older=False))
    bank_time_ends_early = reported + timedelta(days=min(waits) - 1)
    bank_time_ends_late = bank_deadline(reported, max(waits))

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
        )
        + ((_resolution_rule(facts),) if covered else ())
        + (("rbi2026.resolution_time",) if newer_rules_cover else ()),
    )


def _ombudsman_wait(facts: CaseFacts, *, older: bool) -> int:
    """How long the bank has before the Ombudsman, for payments under the given rule set: 30 days,
    or the RBI timeline if the liability rules cover the payment and it is longer."""
    if rules_cover(facts.how_money_left, older) is False:
        return OMBUDSMAN_MIN_WAIT_DAYS
    if older:
        days = RESOLUTION_DAYS_OLDER_RULES
    else:
        days = RESOLUTION_DAYS_CROSS_BORDER if facts.cross_border else RESOLUTION_DAYS_DOMESTIC
    return max(OMBUDSMAN_MIN_WAIT_DAYS, days)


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
    partial = False  # some payments may not count
    several = facts.over_several_days

    if facts.transaction_date > COMPENSATION_LAST_FRAUD_DATE:
        blockers.append("the scheme covers frauds up to one year from 1 Jan 2027")
    elif facts.transaction_date > COMPENSATION_SURELY_COVERS_UNTIL:
        open_points.append(
            "ask the bank whether the scheme still covers a fraud on this date: RBI counts its "
            "one year from an effective date the rules don't state"
        )
    elif facts.final_transaction_date > COMPENSATION_SURELY_COVERS_UNTIL:
        partial = True
        open_points.append(
            "ask the bank whether the scheme covers the payments after "
            f"{format_day(COMPENSATION_SURELY_COVERS_UNTIL)}: RBI counts its one year from an "
            "effective date the rules don't state"
        )
    if facts.transaction_date <= COMPENSATION_LAST_FRAUD_DATE < facts.final_transaction_date:
        partial = True
        open_points.append(
            f"payments after {format_day(COMPENSATION_LAST_FRAUD_DATE)} are outside the scheme"
        )
    if facts.gross_loss_inr > COMPENSATION_MAX_GROSS_LOSS:
        blockers.append("the gross loss is more than ₹50,000")
    if facts.victim_is_individual is False:
        blockers.append("only individuals (including sole proprietors) can claim")
    elif facts.victim_is_individual is None:
        open_points.append("confirm the victim is an individual or a sole proprietor")
    if liability_rules_cover(facts) is False:
        blockers.append(
            "the scheme is for fraudulent electronic banking transactions, and a payment the "
            "victim chose to make after being deceived likely isn't one"
        )
    if facts.compensation_claimed_before is True:
        blockers.append("compensation can be claimed only once in a lifetime")
    elif facts.compensation_claimed_before is None:
        open_points.append("confirm no compensation has been claimed before")

    due, latest = victim_deadline(facts.transaction_date, REPORTING_WINDOW_DAYS)
    channels = (
        ("the bank", facts.reported_to_bank_on),
        ("cybercrime.gov.in or 1930", facts.reported_to_ncrp_on),
    )
    of_last = " of the last payment" if several else ""
    for label, reported_on in channels:
        window = reporting_window(facts, reported_on or today)
        if window is ReportingWindow.LATER_ONLY:
            partial = True
        if reported_on is None:
            if today <= due:
                open_points.append(f"report to {label} by {format_day(due)}")
            elif today <= latest:
                open_points.append(
                    f"report to {label} today; the window may close on {format_day(latest)}"
                )
            elif window is ReportingWindow.LATER_ONLY:
                open_points.append(
                    f"report to {label} today: the first payment's 5 calendar days are over, so "
                    "only later payments may still count, and the bank may count from the first"
                )
            else:
                blockers.append(f"it wasn't reported to {label} within 5 calendar days{of_last}")
        elif window is ReportingWindow.CLOSED:
            blockers.append(f"it was reported to {label} after 5 calendar days{of_last}")
        elif window is ReportingWindow.LATER_ONLY:
            open_points.append(
                f"it was reported to {label} more than 5 calendar days after the first payment: "
                "only later payments may count, and the bank may count from the first"
            )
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
        partial=partial,
    )
