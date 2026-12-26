"""The case the agent is working on: the facts recorded so far, and today's date.

A conversation starts with no facts at all, but `CaseFacts` needs at least the transaction date
and the amount lost. So a case keeps the facts it knows as a plain dict, and builds `CaseFacts`
from it once the required ones are there.

Every update is checked before it is saved, and a rejected update changes nothing. That matters
because updates come from the model: a wrong or inconsistent fact must be refused with a reason
the model can act on (ask the victim again), never half-applied.

For now the case lives in memory. Next it moves into a database, because in this design the
database, not the chat history, is the agent's memory.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fraud_recovery.deadlines import BankOutcome, CaseFacts, ComplaintNumber, MoneyLeft, Rupees
from fraud_recovery.evidence import Recorded
from fraud_recovery.outbox import Proposal
from fraud_recovery.regime import Regime, regime_for

REQUIRED_FACTS = ("transaction_date", "gross_loss_inr")
# Facts the model only suggests: no letter states them until the victim confirms (confirm.py).
CONFIRM_FIRST = frozenset({"how_money_left"})
# Every fact name, so the `forget` list shows up as an enum in the tool's JSON Schema.
FactName = Literal[tuple(CaseFacts.model_fields)]  # type: ignore[valid-type]


# Every fact a case can hold, as tool input: record_facts (through FactsUpdate) and the MCP
# server's tools. The docstrings and field descriptions end up in the JSON Schema a model sees,
# so they are written for the model: they are instructions.
class FactFields(BaseModel):
    """Facts about a digital banking fraud case in India. Give only the ones you know."""

    model_config = ConfigDict(extra="forbid")

    transaction_date: date | None = Field(
        default=None,
        description="Date in India (YYYY-MM-DD) of the first fraudulent transaction",
    )
    last_transaction_date: date | None = Field(
        default=None,
        description=(
            "Date in India (YYYY-MM-DD) of the last fraudulent transaction, only if money was "
            "taken on more than one day"
        ),
    )
    gross_loss_inr: Rupees | None = Field(
        default=None, gt=0, description="Total amount taken by the fraud, in rupees"
    )
    recovered_inr: Rupees | None = Field(
        default=None, ge=0, description="Amount already returned to the victim, in rupees"
    )
    cross_border: bool | None = Field(
        default=None, description="True if any transaction went to a merchant or account abroad"
    )
    credit_card: bool | None = Field(
        default=None, description="True if the money was taken through a credit card"
    )
    victim_is_individual: bool | None = Field(
        default=None,
        description="True for an individual or a sole proprietor; false for a company or firm",
    )
    compensation_claimed_before: bool | None = Field(
        default=None,
        description="True if the victim has claimed RBI's fraud compensation before (any bank)",
    )
    how_money_left: MoneyLeft | None = Field(
        default=None,
        description=(
            "How the money left, only from what the victim said; if it isn't clear, ask. "
            "taken_without_victim: someone else made the payment and the victim gave nobody a "
            "code, PIN or password (hacked account, cloned card, SIM swap). credentials_tricked: "
            "someone else made it with a code, PIN or password the victim was tricked into "
            "giving. paid_under_threat: the victim made the payment because of threats (for "
            "example a fake police 'digital arrest'). paid_after_deception: the victim chose to "
            "pay because of a lie (a fake investment, job, sale or refund)."
        ),
    )
    reported_to_bank_on: date | None = Field(
        default=None, description="Date the fraud was reported to the bank"
    )
    bank_complaint_number: ComplaintNumber | None = Field(
        default=None, description="The complaint or reference number the bank gave"
    )
    reported_to_ncrp_on: date | None = Field(
        default=None,
        description="Date the fraud was reported on cybercrime.gov.in or the 1930 helpline",
    )
    compensation_applied_on: date | None = Field(
        default=None, description="Date the victim applied to the bank for compensation"
    )
    compensation_received_on: date | None = Field(
        default=None, description="Date the compensation was paid"
    )
    bank_replied_on: date | None = Field(
        default=None, description="Date of the bank's final reply to the fraud complaint"
    )
    bank_outcome: BankOutcome | None = Field(
        default=None, description="What the bank's final reply said"
    )
    ombudsman_filed_on: date | None = Field(
        default=None, description="Date a complaint was filed with the RBI Ombudsman"
    )


class FactsUpdate(FactFields):
    """Facts about the case. Give only the ones you learned; null changes nothing."""

    # Deleting is explicit. When null meant "delete", a live run wiped the transaction date and
    # the amount: the model didn't know they were saved and sent null for "unknown".
    forget: list[FactName] = Field(  # type: ignore[valid-type]
        default_factory=list,
        description="Facts the victim says were wrong or untrue, to delete",
    )


class FactsRejected(ValueError):
    """An update was refused; the message says why, in words the model can pass on."""


@dataclass
class Case:
    today: date
    known: dict[str, Any] = field(default_factory=dict)
    outbox: list[Proposal] = field(default_factory=list)  # drafts for the victim to approve
    # What the victim answered in the app itself, by fact name. None: they aren't sure.
    answers: dict[str, Any] = field(default_factory=dict)
    # Payments read from the victim's SMS and screenshots, with what they decided about each.
    payments: list[Recorded] = field(default_factory=list)

    @property
    def facts(self) -> CaseFacts | None:
        """The full, validated facts, or None while a required fact is still missing."""
        if self.missing():
            return None
        return CaseFacts.model_validate(self.known)

    @property
    def regime(self) -> Regime | None:
        when = self.known.get("transaction_date")
        return regime_for(when) if when is not None else None

    def confirmed(self, name: str) -> bool:
        """Whether the saved value is the one the victim confirmed in the app."""
        return name in self.known and self.answers.get(name) == self.known[name]

    @property
    def letter_facts(self) -> dict[str, Any]:
        """The facts a letter may state: all but the ones the victim has yet to confirm."""
        return {
            name: value
            for name, value in self.known.items()
            if name not in CONFIRM_FIRST or self.confirmed(name)
        }

    @property
    def letter_case_facts(self) -> CaseFacts | None:
        """Like `facts`, but with only what a letter may state. Letters decide with these too:
        an unconfirmed reading of how the money left must not open a step early."""
        if self.missing():
            return None
        return CaseFacts.model_validate(self.letter_facts)

    def answer(self, name: str, value: Any) -> None:
        """The victim's own answer in the app, which wins over what was saved. None: not sure."""
        if name not in CONFIRM_FIRST:
            raise ValueError(f"{name} isn't a fact the app asks about")
        if value is None:
            self.known = {n: v for n, v in self.known.items() if n != name}
        else:
            self.record({name: value})
        self.answers[name] = self.known.get(name)

    def missing(self) -> list[str]:
        """The required facts we don't have yet."""
        return [name for name in REQUIRED_FACTS if name not in self.known]

    def record(self, update: Mapping[str, Any] | FactsUpdate) -> list[str]:
        """Merge new facts into the case and return the names that were given.

        None means "not known" and changes nothing; the names in `forget` are deleted (a
        correction). Raises FactsRejected, and changes nothing, if a value is invalid or the facts
        would no longer fit together.
        """
        try:
            checked = FactsUpdate.model_validate(update)
        except ValidationError as error:
            raise FactsRejected(_explain(error)) from None
        passed = checked.model_dump(exclude_unset=True, exclude={"forget"})
        given = {name: value for name, value in passed.items() if value is not None}
        forget = set(checked.forget)
        if clash := sorted(forget & given.keys()):
            raise FactsRejected(f"{', '.join(clash)}: given and forgotten at once")
        if not given and not forget:
            raise FactsRejected("no facts were given")

        merged = {name: value for name, value in self.known.items() if name not in forget}
        merged |= given
        for name, value in merged.items():
            if isinstance(value, date) and value > self.today:
                raise FactsRejected(f"{name} ({value}) is after today ({self.today})")
        if all(name in merged for name in REQUIRED_FACTS):
            # The cross-checks (dates in order, steps that need earlier steps, amounts) live in
            # CaseFacts, so they run as soon as the required facts are known.
            try:
                CaseFacts.model_validate(merged)
            except ValidationError as error:
                raise FactsRejected(_explain(error)) from None
        for name in forget & self.known.keys():  # taken back, so ask again if it comes back
            self.answers.pop(name, None)
        self.known = merged
        return list(given)


def _explain(error: ValidationError) -> str:
    """Pydantic's errors as one short line, without its links and input dumps."""
    parts = []
    for item in error.errors(include_url=False, include_input=False):
        where = ".".join(str(part) for part in item["loc"])
        message = item["msg"].removeprefix("Value error, ")
        parts.append(f"{where}: {message}" if where else message)
    return "; ".join(parts)
