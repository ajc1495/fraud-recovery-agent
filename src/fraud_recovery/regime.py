"""Which set of RBI rules governs a fraudulent transaction.

RBI's amended directions on fraudulent electronic banking transactions "shall apply in cases of
electronic banking transactions undertaken by customers of a bank on or after January 1, 2027"
(Commercial Banks - Responsible Business Conduct - Third Amendment Directions, 2026, para 3(2)).
Older transactions stay under the 2017 framework on limiting customer liability.

So the **transaction date** decides the regime, not the date the victim reports it. That date
has to be the calendar day **in India**: a payment at 00:30 IST on 1 Jan 2027 is still
31 Dec 2026 in UTC.
"""

from datetime import date, datetime, timedelta, timezone
from enum import StrEnum

IST = timezone(timedelta(hours=5, minutes=30), name="IST")  # fixed offset, India has no DST

AMENDMENT_EFFECTIVE_DATE = date(2027, 1, 1)


class Regime(StrEnum):
    RBI_2017 = "rbi_2017"  # 2017 circular: limiting liability of customers
    RBI_2026 = "rbi_2026"  # 2026 amendment directions, for transactions from 1 Jan 2027


def to_ist_date(moment: datetime) -> date:
    """The calendar day in India at which a timezone-aware moment happened."""
    if moment.tzinfo is None:
        raise ValueError("timestamp has no timezone, so we can't tell which day it was in India")
    return moment.astimezone(IST).date()


def regime_for(transaction_date: date) -> Regime:
    """The rule set that governs a transaction made on `transaction_date` (a date in IST)."""
    if isinstance(transaction_date, datetime):  # datetime is a subclass of date, so check first
        raise TypeError("pass a date in IST (see to_ist_date), not a datetime")
    if transaction_date >= AMENDMENT_EFFECTIVE_DATE:
        return Regime.RBI_2026
    return Regime.RBI_2017


def crosses_rule_change(first: date, last: date | None) -> bool:
    """True for a fraud that began before 1 Jan 2027 and went on after it: its payments fall under
    both rule sets (para 3(2) goes by each transaction's date)."""
    return last is not None and regime_for(first) is not regime_for(last)
