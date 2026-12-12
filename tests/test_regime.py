from datetime import UTC, date, datetime

import pytest

from fraud_recovery.regime import Regime, regime_for, to_ist_date


@pytest.mark.parametrize(
    ("transaction_date", "expected"),
    [
        (date(2025, 6, 1), Regime.RBI_2017),
        (date(2026, 12, 31), Regime.RBI_2017),  # last day of the old rules
        (date(2027, 1, 1), Regime.RBI_2026),  # first day of the new rules
        (date(2027, 8, 15), Regime.RBI_2026),
    ],
)
def test_regime_switches_on_1_jan_2027(transaction_date, expected):
    assert regime_for(transaction_date) is expected


def test_midnight_in_india_counts_as_the_new_day():
    # 19:00 UTC on 31 Dec 2026 is 00:30 IST on 1 Jan 2027, so the new rules apply.
    moment = datetime(2026, 12, 31, 19, 0, tzinfo=UTC)
    assert to_ist_date(moment) == date(2027, 1, 1)
    assert regime_for(to_ist_date(moment)) is Regime.RBI_2026


def test_naive_timestamp_is_rejected():
    with pytest.raises(ValueError, match="no timezone"):
        to_ist_date(datetime(2026, 12, 31, 23, 0))


def test_datetime_must_be_converted_first():
    with pytest.raises(TypeError, match="to_ist_date"):
        regime_for(datetime(2027, 1, 1, 10, 0, tzinfo=UTC))
