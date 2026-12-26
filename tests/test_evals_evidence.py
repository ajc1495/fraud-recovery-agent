"""The evidence reader's measure (evals/evidence.py), and the bar it must pass."""

import pytest

from fraud_recovery.cli import main
from fraud_recovery.evals.evidence import (
    CRITICAL,
    SETS,
    evaluate,
    format_report,
    load_cases,
    parse_cases,
)


@pytest.mark.parametrize("which", SETS)
def test_no_value_is_ever_read_wrongly(which):
    report = evaluate(load_cases(which))
    assert report.critical_wrong == 0, report.problems
    assert sum(report.wrong.values()) == 0, report.problems


def test_the_tune_set_reads_completely():
    report = evaluate(load_cases("tune"))
    assert sum(report.missing.values()) == 0, report.problems


def test_the_sets_are_apart_and_big_enough():
    tune, check = load_cases("tune"), load_cases("check")
    assert len(tune) >= 25 and len(check) >= 20
    assert not {c.text for c in tune} & {c.text for c in check}


def test_a_missing_and_a_wrong_value_are_told_apart():
    [case] = parse_cases(
        """
        [[sms]]
        id = "x"
        text = "Rs 500 debited on 26-12-26 UPI Ref 612345678901"
        [[sms.payment]]
        kind = "debit"
        amount = "700"
        on = 2026-12-26
        reference = "612345678901"
        account = "1234"
        """
    )
    report = evaluate([case])
    assert (report.wrong["amount"], report.missing["account"], report.wrong["rail"]) == (1, 1, 1)
    assert report.critical_wrong == 1
    assert "x[0]: amount WRONG: expected 700, read 500" in report.problems
    assert "x[0]: account missing: expected 1234, read nothing" in report.problems
    assert "  wrong critical values: 1 (FAIL)" in format_report("x", [case], report)


def test_a_payment_too_many_or_too_few_is_reported():
    [case] = parse_cases(
        """
        [[sms]]
        id = "x"
        text = "Hello"
        [[sms.payment]]
        kind = "debit"
        """
    )
    report = evaluate([case])
    assert "x: 1 payment(s) expected, 0 read" in report.problems
    assert report.missing["kind"] == 1


def test_bad_sets_are_refused():
    with pytest.raises(ValueError, match="unknown fields"):
        parse_cases('[[sms]]\nid = "x"\ntext = "t"\n[[sms.payment]]\nbalance = "1"')
    with pytest.raises(ValueError, match="duplicate case ids"):
        parse_cases(
            '[[sms]]\nid = "x"\ntext = "a"\n[[sms.payment]]\n'
            '[[sms]]\nid = "x"\ntext = "b"\n[[sms.payment]]\n'
        )


def test_the_command_passes(capsys):
    assert main(["evidence", "eval"]) == 0
    out = capsys.readouterr().out
    assert "wrong critical values: 0 (PASS)" in out
    assert all(name in out for name in CRITICAL)
