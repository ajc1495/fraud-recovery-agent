"""Reading payments from SMS and screenshot text (evidence.py). Made-up messages, in the shapes
Indian banks and payment apps use."""

from datetime import date, time
from decimal import Decimal

import pytest

from fraud_recovery.evidence import (
    Kind,
    Payment,
    Rail,
    clean,
    ground,
    mask_accounts,
    messages,
    read_message,
    read_payments,
    same_payment,
    sms_messages,
    totals,
)
from fraud_recovery.safety import SECRET_MARK, luhn_ok

TODAY = date(2027, 1, 4)
DEC_26 = date(2026, 12, 26)
REF = "612345678901"


def read(text: str) -> Payment:
    [payment] = read_payments(sms_messages(clean(text)), TODAY)
    return payment


def fields(payment: Payment) -> dict:
    return payment.model_dump(exclude={"found"}, exclude_defaults=True)


# ------------------------------------------------------------------ bank formats

FORMATS = {
    "upi, VPA in brackets": (
        "Rs.9,500.00 debited from a/c **1234 on 26-12-26 to VPA fraud@ybl(UPI Ref No "
        "612345678901). Not you? Call on 18002586161 to report",
        {"amount": Decimal("9500.00"), "rail": Rail.UPI, "other_upi": "fraud@ybl"},
    ),
    "upi, one detail per line": (
        "Sent Rs.500.00\nFrom HDFC Bank A/C x1234\nTo RAMESH KUMAR\nOn 26/12/26\nRef "
        "612345678901\nNot You?",
        {"amount": Decimal("500.00"), "account": "1234"},  # no "UPI" in it: no rail
    ),
    "debited by, no currency": (
        "Dear UPI user A/C X1234 debited by 500.0 on date 26Dec26 trf to RAMESH KUMAR Refno "
        "612345678901. If not u? call 1800111109.",
        {"amount": Decimal("500.0"), "rail": Rail.UPI},
    ),
    "upi number after a colon": (
        "Acct XX234 debited for Rs 500.00 on 26-Dec-26; RAMESH KUMAR credited. UPI:612345678901.",
        {"amount": Decimal("500.00"), "account": "234"},
    ),
    "statement-style narration": (
        "INR 500.00 debited\nA/c no. XX1234\n26-12-26, 23:42:05\nUPI/P2A/612345678901/RAMESH KU",
        {"amount": Decimal("500.00"), "at": time(23, 42, 5)},
    ),
    "balance in brackets after": (
        "Rs.500.00 Dr. from A/C XXXXXX1234 and Cr. to ramesh@okaxis. Ref:612345678901. "
        "AvlBal:Rs1234.50(2026:12:26 23:42:05).",
        {"amount": Decimal("500.00"), "other_upi": "ramesh@okaxis", "at": time(23, 42, 5)},
    ),
    "debited to your account": (
        "An amount of INR 500.00 has been DEBITED to your account XXX1234 on 26/12/2026 towards "
        "UPI/612345678901/RAMESH. Total Avail.bal INR 1,234.50",
        {"amount": Decimal("500.00"), "account": "1234"},
    ),
    "balance after the amount": (
        "A/c XX1234 debited INR 500.00 Dt 26-12-26 23:42:05 thru UPI:612345678901.Bal INR "
        "1,234.50 Not u?",
        {"amount": Decimal("500.00")},
    ),
}


@pytest.mark.parametrize("text, expected", FORMATS.values(), ids=FORMATS)
def test_upi_debits_in_each_banks_shape(text, expected):
    payment = read(text)
    assert (payment.kind, payment.on, payment.reference) == (Kind.DEBIT, DEC_26, REF)
    assert fields(payment).items() >= expected.items()
    assert payment.warnings == ()


def test_a_card_payment_has_its_card_and_no_reference():
    payment = read(
        "Rs.9500 spent on HDFC Bank Credit Card XX1234 at AMAZON on 2026-12-26:14:32:05.Avl "
        "Lmt:INR 50,000.00"
    )
    assert fields(payment) == {
        "kind": Kind.DEBIT,
        "amount": Decimal("9500"),
        "on": DEC_26,
        "at": time(14, 32, 5),
        "rail": Rail.CARD,
        "card": "1234",
        "credit_card": True,
    }


def test_a_debit_card_is_not_a_credit_card():
    payment = read("Rs 750 spent on your Debit Card ending 5566 at SHOP on 21-12-26")
    assert (payment.card, payment.credit_card, payment.rail) == ("5566", False, Rail.CARD)


def test_imps_to_an_account_keeps_both_sides_apart():
    payment = read(
        "Rs.5000 debited from A/c XX1234 on 26-12-26 IMPS Ref no 612345678901 to A/c XX5678"
    )
    assert (payment.rail, payment.account, payment.other_account) == (Rail.IMPS, "1234", "5678")


def test_a_utr_shape_without_utr_neft_or_rtgs_is_not_a_reference():
    assert read("Rs 500 debited on 26-12-26. Ref ABCD123456789012").reference is None


def test_an_neft_utr_is_read_whole():
    payment = read(
        "INR 50,000.00 debited from A/c XX1234 on 26-DEC-26 for NEFT to RAMESH UTR HDFCN52026122612"
    )
    assert (payment.rail, payment.reference) == (Rail.NEFT, "HDFCN52026122612")


def test_a_payment_apps_receipt_keeps_its_own_id_apart_from_the_utr():
    payment = read(
        "Paid to\nRamesh\n₹1,25,000\nTransaction ID T2612262342123456789\nDebited from XX4821\n"
        "UTR: 401234567890\n26 Dec 2026 11:42 PM"
    )
    assert (payment.amount, payment.reference) == (Decimal("125000"), "401234567890")
    assert (payment.app_id, payment.at) == ("T2612262342123456789", time(23, 42))


def test_a_receipt_with_both_upi_ids_takes_the_one_paid_to():
    payment = read(
        "₹500\nPaid to Ramesh Kumar\nramesh.k@okaxis\n26 Dec 2026, 11:42 pm\nUPI transaction ID\n"
        "612345678901\nFrom: victim@okhdfcbank"
    )
    assert (payment.other_upi, payment.reference) == ("ramesh.k@okaxis", REF)


# ------------------------------------------------------------------ kinds


@pytest.mark.parametrize(
    "text, kind",
    [
        ("Your UPI txn of Rs 500.00 to ramesh@okaxis failed. Ref 612345678901", Kind.FAILED),
        ("ramesh@okaxis has requested money of Rs 5000 from you.", Kind.REQUEST),
        (
            "Rs 500.00 credited to A/c XX1234 on 27-12-26 as reversal of UPI txn Ref 612345678901",
            Kind.REVERSAL,
        ),
        ("Refund of Rs 500 credited to your A/c XX1234 on 27-12-26", Kind.REVERSAL),
        ("ur A/cX1234 credited by Rs500 on 26Dec26 by (Ref no 612345678901)", Kind.CREDIT),
        ("Received from Ramesh\nramesh@okaxis\n₹500\n26 Dec 2026", Kind.CREDIT),
        # A footer about refunds doesn't make a debit money given back.
        (
            "Rs 500 debited from A/c XX1234 on 26-12-26. To get a refund, call your bank.",
            Kind.DEBIT,
        ),
    ],
)
def test_kinds(text, kind):
    assert read(text).kind is kind


@pytest.mark.parametrize(
    "text, kind",
    [
        # A request that also says "received": the request wins.
        ("You have received a payment request of Rs 2,500 from x@ybl.", Kind.REQUEST),
        ("x@ybl is requesting Rs 1,500.00 from you via UPI.", Kind.REQUEST),
        ("If you didn't request this, call us. Rs 500 debited on 26-12-26", Kind.DEBIT),
        # Money that came back, though the payment had failed.
        (
            "INR 5,000.00 was reversed to your A/c XX1122 on 24-12-26 for failed UPI txn",
            Kind.REVERSAL,
        ),
        ("Rs 500 refunded to your account on 27-12-26", Kind.REVERSAL),
        # A promise is not money back.
        (
            "Txn of Rs 500 failed. Amount, if debited, will be reversed to your account.",
            Kind.FAILED,
        ),
        ("Rs 500 failed on 26-12-26; it shall be refunded to your card", Kind.FAILED),
        ("Rs 500 failed. It may be reversed to your account in 2 days", Kind.FAILED),
    ],
)
def test_requests_and_money_back_said_other_ways(text, kind):
    assert read(text).kind is kind


def test_an_account_after_beneficiary_is_the_other_sides():
    payment = read(
        "your NEFT of INR 60,000.00 debited on 01-12-26 to beneficiary RAJ ENTERPRISES A/c "
        "XXXX5544. UTR: SBIN226350123456"
    )
    assert (payment.account, payment.other_account) == (None, "5544")


def test_money_promised_back_after_a_debit_is_still_a_debit():
    assert (
        read("Rs 500 debited on 26-12-26. If it fails, a refund will be credited.").kind
        is Kind.DEBIT
    )


def test_money_in_first_is_a_credit_even_with_a_debit_word_after():
    payment = read("Rs 500 credited to your A/c XX1234 on 26-12-26, transferred from A/c XX9999")
    assert (payment.kind, payment.account, payment.other_account) == (Kind.CREDIT, "1234", "9999")


def test_two_of_the_victims_accounts_give_none():
    payment = read("Rs 500 debited from A/c XX1234 and A/c XX5678 on 26-12-26")
    assert payment.account is None
    assert payment.warnings == ("more than one account (1234, 5678): check which is which",)


def test_money_in_takes_the_upi_id_it_came_from():
    payment = read("Received Rs 500 from payer@ybl to victim@okhdfcbank on 26-12-26")
    assert (payment.kind, payment.other_upi) == (Kind.CREDIT, "payer@ybl")


def test_two_upi_ids_paid_to_give_none():
    payment = read("Rs 500 debited on 26-12-26 to ramu@ybl and to shamu@ybl")
    assert payment.other_upi is None
    assert payment.warnings == (
        "more than one UPI ID (ramu@ybl, shamu@ybl): check who got the money",
    )


def test_money_given_back_names_the_victims_own_account_as_theirs():
    payment = read("Rs 500.00 credited to A/c XX1234 on 27-12-26 as reversal of a UPI txn")
    assert (payment.account, payment.other_account) == ("1234", None)


def test_money_in_from_another_account_names_it_as_the_other_side():
    payment = read(
        "Rs 10,000 credited to your a/c XX1234 by IMPS from A/c XX9999. Avl bal Rs 10,500"
    )
    assert (payment.kind, payment.amount) == (Kind.CREDIT, Decimal("10000"))
    assert (payment.account, payment.other_account) == ("1234", "9999")


@pytest.mark.parametrize(
    "text",
    [
        "482913 is OTP for txn of INR 9500.00 at AMAZON on card XX1234. Do not share.",
        "OTP has been sent to your registered mobile for a txn of Rs 500 at AMAZON",
    ],
)
def test_an_otp_message_is_not_a_payment(text):
    payment = read(text)
    assert payment.otp_message and payment.is_empty


def test_a_message_with_a_masked_code_is_not_a_payment():
    # No "OTP" in it, but a code was found and masked: a code message, whatever else it says.
    payment = read("Your verification code is 482913 to approve the payment of Rs 500 to x@ybl")
    assert payment.otp_message and payment.amount is None


def test_the_otp_code_never_survives_cleaning():
    assert "482913" not in clean("482913 is OTP for txn of INR 9500.00. Do not share.")


def test_a_debit_that_warns_about_otps_is_still_a_debit():
    payment = read(
        "Rs.500.00 debited from A/c XX1234 on 26-12-26 UPI Ref 612345678901. Never share OTP."
    )
    assert (payment.kind, payment.otp_message) == (Kind.DEBIT, False)


# ------------------------------------------------------------------ when unsure, read nothing


def test_two_amounts_give_none_and_say_so():
    payment = read("Rs 500 debited from A/c XX1234 on 26-12-26 and Rs 700 debited on 26-12-26")
    assert payment.amount is None
    assert payment.warnings == (
        "more than one amount (Rs 500, Rs 700): check which one is the payment",
    )


def test_two_dates_give_none_and_say_so():
    payment = read("Rs 500 debited from A/c XX1234 on 26-12-26, reported on 27-12-26")
    assert payment.on is None and "more than one date" in payment.warnings[0]


def test_two_references_give_none():
    payment = read("Rs 500 debited on 26-12-26. UPI Ref 612345678901. RRN 612345678902")
    assert payment.reference is None and "more than one reference" in payment.warnings[0]


def test_a_date_after_today_is_not_read():
    payment = read("Rs.500.00 debited from A/c XX1234 on 26-12-27 UPI Ref 612345678901")
    assert payment.on is None
    assert payment.warnings == ("the date 26 Dec 2027 is after today: check it",)


def test_dates_are_day_first():
    assert read("Rs 500 debited on 01-02-27").on is None  # 1 Feb 2027 is after today
    assert read("Rs 500 debited on 03-01-27").on == date(2027, 1, 3)


def test_an_impossible_date_is_not_read():
    assert read("Rs 500 debited on 31-02-26").on is None


@pytest.mark.parametrize(
    "token, why",
    [("61234S678901", "has letters among its digits"), ("61234567890", "has 11 digits")],
)
def test_a_reference_that_may_be_misread_is_reported_not_fixed(token, why):
    payment = read(f"Rs 500 debited from A/c XX1234 on 26-12-26. UPI Ref No {token}")
    assert payment.reference is None
    assert payment.warnings[0].startswith(f"the reference {token} {why}")


def test_a_twelve_digit_app_id_is_flagged_not_taken():
    payment = read("Rs 500 debited on 26-12-26. Transaction ID 612345678901")
    assert (
        payment.reference is None and "labelled as an app's transaction ID" in payment.warnings[0]
    )


def test_amounts_in_words_are_not_read():
    payment = read("Rs 1.5 lakh debited from A/c XX1234 on 26-12-26")
    assert payment.amount is None
    assert payment.warnings == ('"Rs 1.5 lakh" is written partly in words, so it wasn\'t read',)


def test_a_foreign_amount_is_flagged():
    payment = read("USD 120.00 spent on Credit Card XX1234 at SHOP on 26-12-26")
    assert payment.amount is None and "isn't in rupees" in payment.warnings[0]


def test_balances_and_limits_are_never_the_amount():
    payment = read(
        "Rs 500 debited from A/c XX1234 on 26-12-26. Avl Bal Rs 12,000. Avl Lmt Rs 9,000"
    )
    assert payment.amount == Decimal("500")


@pytest.mark.parametrize("text", ["Rs  500 debited on 26-12-26", "₹ 500 debited on 26-12-26"])
def test_space_after_the_currency(text):
    assert read(text).amount == Decimal("500")


def test_indian_digit_grouping():
    assert read("Rs 1,25,000.50 debited on 26-12-26").amount == Decimal("125000.50")


# ------------------------------------------------------------------ grounding and masking


def test_every_value_is_found_in_the_message():
    text = (
        "Rs.9,500.00 debited from a/c **1234 on 26-12-26 to VPA fraud@ybl(UPI Ref No 612345678901)"
    )
    payment = read(text)
    assert set(payment.found) == {"amount", "on", "reference", "account", "other_upi"}
    assert all(found in text for found in payment.found.values())


def test_ground_drops_a_value_the_message_does_not_have():
    text = "Rs 500 debited on 26-12-26 UPI Ref 612345678901"
    payment = read_message(text, TODAY)
    added = payment.model_copy(
        update={
            "reference": "612345678999",
            "found": {**payment.found, "reference": "612345678999"},
        }
    )
    grounded = ground(added, text)
    assert grounded.reference is None and "reference" not in grounded.found
    assert grounded.amount == Decimal("500")
    assert grounded.warnings[-1] == "not in the message, so dropped: reference"


def test_ground_keeps_a_payment_whose_values_are_all_there():
    text = "Rs 500 debited on 26-12-26"
    payment = read_message(text, TODAY)
    assert ground(payment, text) is payment


def test_full_account_numbers_are_cut_to_their_last_four_digits():
    assert mask_accounts("debited from A/c 1234567890 on") == "debited from A/c XX7890 on"
    assert mask_accounts("Account No. 3210 9876 5432 10") == "Account No. XX3210"


def test_accounts_are_cut_before_card_numbers_are_looked_for():
    # This account number passes the card checksum: masked as a card first, a UPI payment once
    # came out as a card payment.
    assert luhn_ok("50100123456789")
    text = "Rs.700.00 debited from A/c 50100123456789 on 26-12-26 UPI Ref 612345678902"
    payment = read(text)
    assert (payment.rail, payment.account, payment.card) == (Rail.UPI, "6789", None)
    assert clean(text).startswith("Rs.700.00 debited from A/c XX6789")


def test_a_card_number_is_masked():
    assert clean("card 4111 1111 1111 1111 used") == "card [card number ending 1111 removed] used"
    assert SECRET_MARK in clean("Your OTP is 482913")


# ------------------------------------------------------------------ splitting into messages


def test_a_blank_line_ends_an_sms():
    text = "Rs 500 debited on 26-12-26\n\nRs 500 debited on 26-12-26"
    assert len(sms_messages(text)) == 2


def test_a_message_after_a_blank_line_isnt_part_of_the_one_before():
    text = "Rs 500 debited on 26-12-26 UPI Ref 612345678901\n\nYour a/c XX1234 was used on 27-12-26"
    [payment] = read_payments(sms_messages(text), TODAY)
    assert payment.on == DEC_26


def test_a_new_amount_starts_a_new_message():
    text = "Rs 500 debited on 26-12-26 UPI Ref 612345678901\nRs 700 debited on 26-12-26"
    assert [p.amount for p in read_payments(sms_messages(text), TODAY)] == [
        Decimal("500"),
        Decimal("700"),
    ]


def test_a_receipts_parts_stay_together():
    parts = ["₹500", "Paid to Ramesh", "26 Dec 2026", "UTR: 401234567890"]
    assert messages(parts) == ["₹500\nPaid to Ramesh\n26 Dec 2026\nUTR: 401234567890"]


def test_text_without_a_payment_gives_none():
    assert read_payments(sms_messages("Happy new year from your bank!"), TODAY) == []


# ------------------------------------------------------------------ the same payment twice


def payment(**values) -> Payment:
    base = {"kind": Kind.DEBIT, "amount": Decimal("500"), "on": DEC_26}
    return Payment(**(base | values))


def test_the_same_reference_and_kind_is_the_same_payment():
    assert same_payment(payment(reference=REF), payment(reference=REF)) is True
    assert same_payment(payment(reference=REF), payment(reference="612345678902")) is False


def test_a_reversal_with_the_debits_reference_is_not_the_same_payment():
    reversal = payment(kind=Kind.REVERSAL, reference=REF)
    assert same_payment(payment(reference=REF), reversal) is False


def test_without_references_the_victim_is_asked():
    a, b = payment(other_upi="x@ybl"), payment(other_upi="x@ybl")
    assert same_payment(a, b) is None
    assert same_payment(a, payment(other_upi="y@ybl")) is False
    assert same_payment(a, payment(other_upi="x@ybl", amount=Decimal("501"))) is False


def test_one_reference_missing_is_still_asked_about():
    assert same_payment(payment(reference=REF), payment()) is None


# ------------------------------------------------------------------ totals


def test_totals_are_exact_and_span_the_days():
    fraud = [
        payment(amount=Decimal("0.10"), on=date(2026, 12, 25)),
        payment(amount=Decimal("0.20"), on=date(2026, 12, 27)),
        payment(amount=Decimal("9999.70"), credit_card=True),
    ]
    found = totals(fraud, [payment(kind=Kind.REVERSAL, amount=Decimal("100"))])
    assert found is not None
    assert (found.taken, found.back) == (Decimal("10000.00"), Decimal("100"))
    assert (found.first, found.last, found.credit_card) == (
        date(2026, 12, 25),
        date(2026, 12, 27),
        True,
    )


def test_totals_are_decimal_not_float():
    found = totals([payment(amount=Decimal("0.10")), payment(amount=Decimal("0.20"))], [])
    assert found is not None and str(found.taken) == "0.30"  # in float: 0.30000000000000004


def test_totals_of_money_given_back_alone():
    found = totals([], [payment(kind=Kind.REVERSAL)])
    assert found is not None
    assert (found.taken, found.back, found.first, found.last) == (0, Decimal("500"), None, None)
    assert totals([], []) is None


@pytest.mark.parametrize("missing", ["amount", "on"])
def test_a_counted_payment_needs_its_amount_and_date(missing):
    with pytest.raises(ValueError, match="needs its amount and date"):
        totals([payment(**{missing: None})], [])
    with pytest.raises(ValueError, match="needs its amount and date"):
        totals([payment()], [payment(kind=Kind.REVERSAL, **{missing: None})])
