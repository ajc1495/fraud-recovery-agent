"""The evidence pack (pack.py): a PDF of only the payments the victim confirmed, with only their
messages, no contact that isn't official and no secret. Each test reads the PDF back."""

import io
from datetime import UTC, date, datetime, time
from decimal import Decimal

import pytest
from PIL import Image
from pypdf import PdfReader

from fraud_recovery import pack as pack_module
from fraud_recovery.case import Case
from fraud_recovery.deadlines import BankOutcome
from fraud_recovery.drafting import save_letter
from fraud_recovery.evidence import (
    Kind,
    Payment,
    Rail,
    Recorded,
    Status,
    clean,
    read_payments,
    sms_messages,
)
from fraud_recovery.ledger import Entry, for_pack
from fraud_recovery.outbox import DraftKind
from fraud_recovery.pack import (
    APP,
    IMAGE_HEIGHT,
    NOT_SHOWN,
    TITLE,
    CantPack,
    _jpeg,
    _row,
    _Shot,
    build_pack,
    shown,
    size_text,
)
from fraud_recovery.regime import IST
from fraud_recovery.safety import Redacted
from fraud_recovery.store import Evidence

TODAY = date(2027, 1, 4)
MADE = datetime(2027, 1, 4, 10, 0, tzinfo=IST)
DEBIT_1 = (
    "Rs.9,500.00 debited from a/c **1234 on 26-12-26 to VPA fraud@ybl (UPI Ref No 612345678901)."
)
DEBIT_2 = (
    "Rs.500.00 debited from a/c **1234 on 27-12-26 to VPA fraud@ybl (UPI Ref No 612345678902)."
)
GROCER = (
    "Rs.1,250.00 debited from a/c **1234 on 26-12-26 to VPA grocer@okaxis (UPI Ref No "
    "612345678905)."
)
REVERSAL = "Rs 500.00 credited to A/c XX1234 on 28-12-26 as reversal of UPI txn Ref 612345678902"
OTP = "Your OTP for a payment of Rs 9,500 is 482913. Do not share it with anyone. -HDFC Bank"


def sms(*texts: str, evidence_id: str = "e1") -> tuple[Evidence, list[Payment]]:
    """A paste as the app keeps it (masked), and the payments read from it, in order."""
    masked = clean("\n\n".join(texts))
    evidence = Evidence(evidence_id, "sms", "0" * 64, masked, None, "2027-01-04T09:00:00+05:30")
    return evidence, read_payments(sms_messages(masked), TODAY)


def recorded(evidence: Evidence, payments: list[Payment], *statuses: Status) -> list[Recorded]:
    first = 1 if evidence.id == "e1" else 10
    return [
        Recorded(id=f"p{first + i}", evidence=evidence.id, payment=payment, status=status)
        for i, (payment, status) in enumerate(zip(payments, statuses, strict=True))
    ]


def case(*payments: Recorded, **known) -> Case:
    found = Case(today=TODAY)
    if known:
        found.record(known)
    found.payments = list(payments)
    return found


def text_of(pdf: bytes) -> str:
    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)


def flat(text: str) -> str:
    return " ".join(text.split())


# ------------------------------------------------------------------ what goes in


def test_only_the_confirmed_payments_and_their_messages_go_in():
    evidence, payments = sms(OTP, DEBIT_1, GROCER, REVERSAL)
    statuses = (Status.NOT_COUNTED, Status.FRAUD, Status.NOT_FRAUD, Status.BACK)
    made = build_pack(case(*recorded(evidence, payments, *statuses)), [evidence], MADE)
    shown_text = flat(text_of(made.pdf))
    assert (made.payments, made.messages, made.screenshots, made.notes) == (2, 2, 0, ())
    assert "612345678901" in shown_text and "612345678902" in shown_text
    for left_out in ("482913", "OTP", "612345678905", "grocer@okaxis", "1,250"):
        assert left_out not in shown_text  # the OTP message and the grocer's payment
    assert "Payments taken by the fraud" in shown_text and "Money given back" in shown_text
    assert "₹500 (reversal or refund)" in shown_text


def test_each_payment_quotes_the_message_it_was_read_from():
    evidence, payments = sms(DEBIT_2, DEBIT_1)
    made = build_pack(
        case(*recorded(evidence, payments, Status.FRAUD, Status.FRAUD)), [evidence], MADE
    )
    shown_text = flat(text_of(made.pdf))
    # Numbered by date: 26 Dec is payment 1, though it was pasted second.
    one = shown_text.index("Message 1, for payment 1")
    two = shown_text.index("Message 2, for payment 2")
    assert one < shown_text.index("UPI Ref No 612345678901") < two
    assert two < shown_text.index("UPI Ref No 612345678902", two)


def test_the_same_message_pasted_twice_is_quoted_for_each_payment():
    # Two payments of the same amount on the same day, to the same receiver, with no reference:
    # each is quoted once, from its own message.
    same = "Rs 2,000 debited from A/c XX1234 on 26-12-26 to VPA fraud@ybl"
    evidence, payments = sms(same, same)
    made = build_pack(
        case(*recorded(evidence, payments, Status.FRAUD, Status.FRAUD)), [evidence], MADE
    )
    assert made.messages == 2 and made.notes == ()
    assert "not in the message" in flat(text_of(made.pdf))


def test_a_message_holding_all_of_another_doesnt_take_its_quote():
    # Found by probing: the payment without a time comes first by date, and every piece of
    # its message is in the other message too, which was pasted first. Matched by date, it
    # took the other's message (with a reference that isn't its own), and the other had none.
    with_time = (
        "Rs 2,000 debited from A/c XX1234 on 26-12-26 at 10:42 to VPA fraud@ybl UPI Ref "
        "612345678909"
    )
    without = "Rs 2,000 debited from A/c XX1234 on 26-12-26 to VPA fraud@ybl"
    evidence, payments = sms(with_time, without)
    found = case(*recorded(evidence, payments, Status.FRAUD, Status.FRAUD))
    made = build_pack(found, [evidence], MADE)
    shown_text = flat(text_of(made.pdf))
    assert made.notes == () and made.messages == 2
    first = shown_text.index("Message 1, for payment 1")  # 26 Dec, no time: the second pasted
    second = shown_text.index("Message 2, for payment 2")
    assert shown_text[first:second].endswith(f"{without} ")
    assert with_time in shown_text[second:]


def test_payments_not_in_the_pack_still_hold_their_place_in_the_paste():
    # p1 isn't confirmed, and its message has every piece of p2's: p2's message is still the
    # second one, not the first.
    first = (
        "Rs 2,000 debited from A/c XX1234 on 26-12-26 at 10:42 to VPA fraud@ybl UPI Ref "
        "612345678909"
    )
    second = "Rs 2,000 debited from A/c XX1234 on 26-12-26 to VPA fraud@ybl"
    evidence, payments = sms(first, second)
    found = case(*recorded(evidence, payments, Status.NOT_FRAUD, Status.FRAUD))
    shown_text = flat(text_of(build_pack(found, [evidence], MADE).pdf))
    assert second in shown_text
    assert "612345678909" not in shown_text and "10:42" not in shown_text


def test_a_message_over_several_lines_is_found_again():
    over_lines = (
        "Rs.9,500.00 debited from a/c **1234 on 26-12-26 to VPA fraud@ybl (UPI Ref No\n"
        "612345678901)."
    )
    evidence, payments = sms(over_lines)
    # Read from the message with its spacing made flat: the kept message has the line break.
    assert "\n" in evidence.text and "\n" not in payments[0].found["reference"]
    made = build_pack(case(*recorded(evidence, payments, Status.FRAUD)), [evidence], MADE)
    assert made.messages == 1 and made.notes == ()


def test_contacts_in_a_message_are_removed_but_the_confirmed_receiver_stays():
    debit = (
        "Rs.9,500.00 debited from a/c **1234 on 26-12-26 to VPA 9876543210@ybl (UPI Ref No "
        "916234567890). Not you? Call 9123456780 or visit hdfc-help.example.com"
    )
    evidence, payments = sms(debit)
    made = build_pack(case(*recorded(evidence, payments, Status.FRAUD)), [evidence], MADE)
    shown_text = flat(text_of(made.pdf))
    assert "9876543210@ybl" in shown_text  # a mobile number's shape, but the confirmed receiver
    assert "916234567890" in shown_text  # a reference starting 91 then 6: a phone's shape too
    # The same values in the quoted message, not only in the table: set aside before the cut.
    assert (
        "to VPA 9876543210@ybl (UPI Ref No 916234567890). Not you? Call [contact removed] or visit "
        "[contact removed]"
    ) in shown_text
    assert "9123456780" not in shown_text and "hdfc-help" not in shown_text
    assert "Call [contact removed] or visit [contact removed]" in shown_text
    assert "other than the receivers' UPI IDs, were removed by the app" in shown_text


def test_no_note_about_removed_contacts_when_none_were():
    evidence, payments = sms(DEBIT_1)
    made = build_pack(case(*recorded(evidence, payments, Status.FRAUD)), [evidence], MADE)
    assert "were removed by the app" not in flat(text_of(made.pdf))


def test_a_message_the_gate_would_still_refuse_is_not_quoted(monkeypatch):
    monkeypatch.setattr(pack_module, "redact_contacts", lambda _: Redacted(pack_module.WITHHELD))
    evidence, payments = sms(DEBIT_1)
    made = build_pack(case(*recorded(evidence, payments, Status.FRAUD)), [evidence], MADE)
    shown_text = flat(text_of(made.pdf))
    assert "The app can't show this message safely; see the original on the phone." in shown_text
    assert "were removed by the app" in shown_text


def test_a_message_that_cant_be_found_again_is_not_quoted():
    evidence, payments = sms(DEBIT_1)
    moved = payments[0].model_copy(update={"found": {"amount": "Rs.123.00"}})
    made = build_pack(case(*recorded(evidence, [moved], Status.FRAUD)), [evidence], MADE)
    assert made.messages == 0
    assert made.notes == (
        "the message for payment 1 wasn't found in what you pasted, so it isn't quoted",
    )


def test_the_pack_says_what_it_is_and_has_no_name_path_or_full_number(tmp_path):
    copy = tmp_path / "secret-folder" / "copy.png"
    copy.parent.mkdir()
    Image.new("RGB", (300, 200), "white").save(copy)
    shot = Evidence("e2", "screenshot", "ab" * 32, "x", str(copy), "2027-01-04T09:30:00+05:30")
    evidence, payments = sms(DEBIT_1)
    found = case(*recorded(evidence, payments, Status.FRAUD))
    found.payments.append(
        Recorded(
            id="p2",
            evidence="e2",
            payment=payments[0].model_copy(update={"reference": "612345678909"}),
            status=Status.FRAUD,
        )
    )
    made = build_pack(found, [evidence, shot], MADE)
    assert made.pdf.startswith(b"%PDF-")
    for absent in (b"secret-folder", str(tmp_path).encode(), b"Users", b"50100123456789"):
        assert absent not in made.pdf
    reader = PdfReader(io.BytesIO(made.pdf))
    assert set(reader.metadata) == {"/Title", "/Creator", "/Producer", "/CreationDate"}
    assert (reader.metadata.title, reader.metadata.creator, reader.metadata.producer) == (
        TITLE,
        APP,
        APP,
    )
    shown_text = flat(text_of(made.pdf))
    assert f"Made on 4 Jan 2027 with the {APP} app" in shown_text
    assert "This is a summary made from copies" in shown_text
    assert "Page 1 of 2" in shown_text and "Page 2 of 2" in shown_text
    assert "[" not in shown_text.replace("[contact removed]", "")  # no [blanks] to fill in


# ------------------------------------------------------------------ when there is no pack


def test_no_pack_without_a_confirmed_payment():
    evidence, payments = sms(DEBIT_1, GROCER)
    with pytest.raises(CantPack, match="there is no confirmed payment yet"):
        build_pack(
            case(*recorded(evidence, payments, Status.FOUND, Status.NOT_FRAUD)), [evidence], MADE
        )
    with pytest.raises(CantPack):
        build_pack(case(), [], MADE)


def test_no_pack_that_disagrees_with_the_case():
    evidence, payments = sms(DEBIT_1)
    found = case(
        *recorded(evidence, payments, Status.FRAUD),
        transaction_date=date(2026, 12, 26),
        gross_loss_inr=Decimal(5000),
    )
    with pytest.raises(CantPack, match="more than the ₹5,000 your case says was lost"):
        build_pack(found, [evidence], MADE)
    assert for_pack(found) is None


def test_no_pack_with_a_payment_that_has_no_amount():
    evidence, payments = sms(DEBIT_1)
    broken = payments[0].model_copy(update={"amount": None})
    with pytest.raises(CantPack, match="payment p1 has no amount or date"):
        build_pack(case(*recorded(evidence, [broken], Status.FRAUD)), [evidence], MADE)


CALL = "call 9123456780"


@pytest.mark.parametrize(
    "part",
    ["lead", "complaints", "rows", "totals", "quote", "message added", "shot added", "shot"],
)
def test_the_packs_own_check_reads_every_part_of_it(part, monkeypatch, tmp_path, caplog):
    # Each part made to say a phone number that isn't an official contact, one at a time.
    patches = {
        "lead": ("APP", CALL),
        "complaints": ("_complaints", lambda _: [CALL]),
        "rows": ("_side", lambda _: CALL),
        "totals": ("_n", lambda _: CALL),
        "quote": ("redact_contacts", lambda text: Redacted(text)),  # the message's own number
        "message added": ("_added", lambda item, verb: CALL if verb == "Pasted" else verb),
        "shot added": ("_added", lambda item, verb: CALL if verb == "Added" else verb),
    }
    if part == "shot":
        monkeypatch.setattr(_Shot, "label", property(lambda _: CALL))
    else:
        monkeypatch.setattr(pack_module, *patches[part])
    evidence, payments = sms(DEBIT_1 + " Not you? Call 9123456780")
    shot = screenshot(tmp_path)
    found = case(
        *recorded(evidence, payments, Status.FRAUD), *shot_payments(shot, "612345678903", first=5)
    )
    with pytest.raises(CantPack, match="This is a fault in the app, not something you did"):
        build_pack(found, [evidence, shot], MADE)
    assert "evidence pack refused by its own check" in caplog.text
    monkeypatch.undo()
    assert build_pack(found, [evidence, shot], MADE).screenshots == 1  # unchanged, it is made


def test_the_packs_own_check_reads_the_money_back_rows_too(monkeypatch):
    monkeypatch.setattr(pack_module, "_side", lambda p: CALL if p.kind is Kind.REVERSAL else "-")
    evidence, payments = sms(DEBIT_2, REVERSAL)
    found = case(*recorded(evidence, payments, Status.FRAUD, Status.BACK))
    with pytest.raises(CantPack, match="fault in the app"):
        build_pack(found, [evidence], MADE)


def test_no_pack_when_its_own_check_finds_a_secret(monkeypatch):
    monkeypatch.setattr(pack_module, "clock", lambda _: "OTP 482913")
    evidence, payments = sms(DEBIT_1)
    paid = payments[0].model_copy(update={"at": time(10, 42)})
    with pytest.raises(CantPack, match="fault in the app"):
        build_pack(case(*recorded(evidence, [paid], Status.FRAUD)), [evidence], MADE)


# ------------------------------------------------------------------ the complaints and totals


def test_the_complaints_made_so_far_are_listed():
    evidence, payments = sms(DEBIT_1)
    found = case(
        *recorded(evidence, payments, Status.FRAUD),
        transaction_date=date(2026, 12, 26),
        gross_loss_inr=Decimal(9500),
        reported_to_bank_on=date(2026, 12, 26),
        bank_complaint_number="9123456780",  # a bank ticket can have a mobile number's shape
        reported_to_ncrp_on=date(2026, 12, 27),
        bank_replied_on=date(2027, 1, 2),
        bank_outcome=BankOutcome.PARTIAL_REFUND,
    )
    shown_text = flat(text_of(build_pack(found, [evidence], MADE).pdf))
    assert (
        "Complaints made Reported to the bank on 26 Dec 2026, complaint number 9123456780. "
        "Reported on the 1930 helpline or cybercrime.gov.in on 27 Dec 2026. "
        "The bank replied on 2 Jan 2027: a partial refund."
    ) in shown_text
    assert "Ombudsman" not in shown_text


def test_without_complaints_there_is_no_such_section():
    evidence, payments = sms(DEBIT_1)
    made = build_pack(case(*recorded(evidence, payments, Status.FRAUD)), [evidence], MADE)
    assert "Complaints made" not in text_of(made.pdf)


def test_the_complaint_number_is_named_only_with_the_bank_report():
    evidence, payments = sms(DEBIT_1)
    found = case(
        *recorded(evidence, payments, Status.FRAUD),
        reported_to_bank_on=date(2026, 12, 26),
        ombudsman_filed_on=date(2027, 1, 3),
        bank_replied_on=date(2026, 12, 30),
    )
    shown_text = flat(text_of(build_pack(found, [evidence], MADE).pdf))
    assert "Reported to the bank on 26 Dec 2026. " in shown_text
    assert "Complaint to the RBI Ombudsman filed on 3 Jan 2027." in shown_text
    assert "The bank replied" not in shown_text  # a reply without its outcome isn't stated


def test_the_totals_add_up_the_payments():
    evidence, payments = sms(DEBIT_1, DEBIT_2, REVERSAL)
    found = case(
        *recorded(evidence, payments, Status.FRAUD, Status.FRAUD, Status.BACK),
        transaction_date=date(2026, 12, 26),
        last_transaction_date=date(2026, 12, 27),
        gross_loss_inr=Decimal(40_000),
    )
    shown_text = flat(text_of(build_pack(found, [evidence], MADE).pdf))
    assert "Taken by the fraud: ₹10,000 in 2 payments." in shown_text
    assert "Given back: ₹500 in 1 payment." in shown_text
    assert "Not given back yet: ₹9,500." in shown_text
    assert (
        "The complaint states a total loss of ₹40,000. Only payments with a message or "
        "screenshot in this pack are listed."
    ) in shown_text


def test_no_loss_note_when_the_payments_are_the_whole_loss():
    evidence, payments = sms(DEBIT_1)
    found = case(*recorded(evidence, payments, Status.FRAUD), gross_loss_inr=Decimal(9500))
    shown_text = flat(text_of(build_pack(found, [evidence], MADE).pdf))
    assert "Taken by the fraud: ₹9,500 in 1 payment." in shown_text
    assert "states a total loss" not in shown_text and "Given back" not in shown_text


def test_money_back_alone_has_no_not_given_back_line():
    evidence, payments = sms(REVERSAL)
    made = build_pack(case(*recorded(evidence, payments, Status.BACK)), [evidence], MADE)
    shown_text = flat(text_of(made.pdf))
    assert "Given back: ₹500 in 1 payment." in shown_text
    assert "Taken by the fraud" not in shown_text and "Not given back yet" not in shown_text
    assert "Payments taken by the fraud" not in shown_text


def test_all_of_it_given_back_leaves_nothing_owed():
    evidence, payments = sms(DEBIT_2, REVERSAL)
    found = case(*recorded(evidence, payments, Status.FRAUD, Status.BACK))
    assert "Not given back yet: ₹0." in flat(text_of(build_pack(found, [evidence], MADE).pdf))


def test_more_back_than_taken_has_no_not_given_back_line():
    evidence, payments = sms(DEBIT_2, REVERSAL.replace("500.00", "900.00"))
    found = case(*recorded(evidence, payments, Status.FRAUD, Status.BACK))
    shown_text = flat(text_of(build_pack(found, [evidence], MADE).pdf))
    assert "Given back: ₹900 in 1 payment." in shown_text
    assert "Not given back yet" not in shown_text


# ------------------------------------------------------------------ the table's rows


def entry(**details) -> Entry:
    fields = {"kind": Kind.DEBIT, "amount": Decimal("9500"), "on": date(2026, 12, 26), **details}
    return Entry(id="p1", evidence="e1", payment=Payment(**fields))


def test_a_row_names_each_detail_or_says_it_isnt_there():
    assert _row(1, entry(), "Message 1") == (
        "1",
        "26 Dec 2026",
        "₹9,500",
        "not in the message",
        "not in the message",
        "not in the message",
        "Message 1",
    )


def test_a_row_with_every_detail():
    row = _row(
        2,
        entry(
            at=time(22, 42),
            rail=Rail.UPI,
            account="1234",
            reference="612345678901",
            app_id="T2612261042",
            other_upi="fraud@ybl",
        ),
        "Screenshot 1",
    )
    assert row == (
        "2",
        "26 Dec 2026, 10:42 PM",
        "₹9,500",
        "UPI, from account ending 1234",
        "fraud@ybl",
        "612345678901 (the payment app's own id: T2612261042)",
        "Screenshot 1",
    )


@pytest.mark.parametrize(
    ("details", "how", "side"),
    [
        ({"card": "4321", "credit_card": True}, "credit card ending 4321", "not in the message"),
        ({"card": "4321", "credit_card": False}, "debit card ending 4321", "not in the message"),
        ({"card": "4321"}, "card ending 4321", "not in the message"),
        ({"rail": Rail.IMPS, "other_account": "5678"}, "IMPS", "account ending 5678"),
    ],
)
def test_how_the_money_moved_and_to_whom(details, how, side):
    _, _, _, shown_how, shown_side, _, _ = _row(1, entry(**details), "")
    assert (shown_how, shown_side) == (how, side)


def test_a_reversal_row_says_so():
    assert _row(1, entry(kind=Kind.REVERSAL), "")[2] == "₹9,500 (reversal or refund)"


# ------------------------------------------------------------------ screenshots


def screenshot(tmp_path, evidence_id="e2", size=(500, 400), name="copy.png") -> Evidence:
    path = tmp_path / name
    Image.new("RGB", size, "white").save(path)
    return Evidence(evidence_id, "screenshot", "ab" * 32, "x", str(path), "2027-01-04T09:30:00")


def shot_payments(evidence: Evidence, *references: str, first: int = 1) -> list[Recorded]:
    _, [payment] = sms(DEBIT_1)
    return [
        Recorded(
            id=f"p{i}",
            evidence=evidence.id,
            payment=payment.model_copy(update={"reference": reference}),
            status=Status.FRAUD,
        )
        for i, reference in enumerate(references, start=first)
    ]


def test_a_screenshot_of_several_payments_is_shown_once(tmp_path):
    shot = screenshot(tmp_path)
    made = build_pack(case(*shot_payments(shot, "612345678901", "612345678903")), [shot], MADE)
    assert (made.payments, made.messages, made.screenshots) == (2, 0, 1)
    shown_text = flat(text_of(made.pdf))
    assert "Screenshot 1, for payments 1 and 2" in shown_text
    assert "Added into the app on 4 Jan 2027, from the account holder's own phone." in shown_text
    assert f"SHA-256 fingerprint of the original file: {'ab' * 32}" in shown_text
    assert len(PdfReader(io.BytesIO(made.pdf)).pages) == 2  # the screenshot on its own page


def test_a_hash_that_looks_like_a_phone_number_doesnt_stop_the_pack(tmp_path):
    shot = screenshot(tmp_path)
    shot = Evidence(
        shot.id, shot.kind, "9123456780" + "a" * 54, "x", shot.image_path, shot.added_at
    )
    made = build_pack(case(*shot_payments(shot, "612345678901")), [shot], MADE)
    assert "9123456780" + "a" * 54 in flat(text_of(made.pdf))


def test_a_missing_screenshot_copy_is_noted_and_the_pack_still_made(tmp_path):
    shot = screenshot(tmp_path)
    found = case(*shot_payments(shot, "612345678901"))
    gone = Evidence(
        shot.id, shot.kind, shot.sha256, shot.text, str(tmp_path / "gone.png"), shot.added_at
    )
    made = build_pack(found, [gone], MADE)
    assert made.notes == (
        "the app's copy of screenshot 1 is missing, so it isn't in the pack: add the screenshot "
        "again with /screenshot",
    )
    assert "(The app's copy of this screenshot is missing.)" in flat(text_of(made.pdf))
    no_path = Evidence(shot.id, shot.kind, shot.sha256, shot.text, None, shot.added_at)
    assert build_pack(found, [no_path], MADE).notes == made.notes


def test_a_tall_screenshot_fits_its_page(tmp_path):
    shot = screenshot(tmp_path, size=(1080, 2400))
    made = build_pack(case(*shot_payments(shot, "612345678901")), [shot], MADE)
    page = PdfReader(io.BytesIO(made.pdf)).pages[1]
    [image] = page.images
    assert image.image.size == (720, IMAGE_HEIGHT)
    assert len(made.pdf) < 300_000


def test_screenshots_are_made_smaller_as_jpeg(tmp_path):
    tall = tmp_path / "tall.png"
    Image.new("RGBA", (1080, 2400), "white").save(tall)
    with Image.open(io.BytesIO(_jpeg(tall))) as image:
        assert (image.format, image.size, image.mode) == ("JPEG", (720, IMAGE_HEIGHT), "RGB")
    small = tmp_path / "small.png"
    Image.new("RGB", (400, 300), "white").save(small)
    with Image.open(io.BytesIO(_jpeg(small))) as image:
        assert image.size == (400, 300)  # never made bigger


def test_a_messages_and_screenshots_payments_are_numbered_together(tmp_path):
    shot = screenshot(tmp_path)
    evidence, payments = sms(DEBIT_2)
    [from_shot] = shot_payments(shot, "612345678903")  # 26 Dec: before the SMS's 27 Dec
    from_sms = Recorded(id="p2", evidence="e1", payment=payments[0], status=Status.FRAUD)
    made = build_pack(case(from_shot, from_sms), [evidence, shot], MADE)
    shown_text = flat(text_of(made.pdf))
    assert "Message 1, for payment 2" in shown_text
    assert "Screenshot 1, for payment 1" in shown_text


@pytest.mark.parametrize(
    ("payments", "label"),
    [
        ([2], "Screenshot 1, for payment 2"),
        ([2, 3], "Screenshot 1, for payments 2 and 3"),
        ([1, 2, 4], "Screenshot 1, for payments 1, 2 and 4"),
    ],
)
def test_a_screenshots_label_names_its_payments(payments, label):
    assert _Shot(1, "", "", None, payments).label == label


# ------------------------------------------------------------------ characters and sizes


def test_characters_the_font_lacks_are_marked():
    assert shown("₹9,500 at 10:42 PM\nUTR 61234") == ("₹9,500 at 10:42 PM\nUTR 61234", False)
    assert shown("धन ₹5") == ("?? ₹5", True)


def test_messages_in_another_script_are_shown_with_marks_and_one_note():
    evidence, payments = sms(DEBIT_1 + " धन्यवाद", DEBIT_2 + " धन्यवाद")
    found = case(*recorded(evidence, payments, Status.FRAUD, Status.FRAUD))
    made = build_pack(found, [evidence], MADE)
    assert made.notes == (NOT_SHOWN,)  # once, though two messages have them
    assert "612345678901). ???????" in flat(text_of(made.pdf))


def test_the_days_are_indian_days():
    # The store keeps times in UTC: 8 PM UTC on 3 Jan is 1:30 AM on 4 Jan in India.
    evidence, payments = sms(DEBIT_1)
    utc = Evidence(
        evidence.id, "sms", evidence.sha256, evidence.text, None, "2027-01-03T20:00:00+00:00"
    )
    made = build_pack(
        case(*recorded(utc, payments, Status.FRAUD)), [utc], datetime(2027, 1, 3, 20, 0, tzinfo=UTC)
    )
    shown_text = flat(text_of(made.pdf))
    assert "Made on 4 Jan 2027" in shown_text
    assert "Pasted into the app on 4 Jan 2027" in shown_text


@pytest.mark.parametrize(
    ("size", "text"),
    [
        (0, "1 KB"),
        (1536, "2 KB"),
        (1024 * 1024 - 1, "1024 KB"),
        (1024 * 1024, "1.0 MB"),
        (5_400_000, "5.1 MB"),
    ],
)
def test_sizes_are_shown_in_kb_or_mb(size, text):
    assert size_text(size) == text


# ------------------------------------------------------------------ the letters name the pack


def test_the_ombudsman_form_lists_the_pack_when_one_can_be_made():
    evidence, payments = sms(DEBIT_1)
    facts = {
        "transaction_date": date(2026, 12, 26),
        "gross_loss_inr": Decimal(9500),
        "reported_to_bank_on": date(2026, 12, 26),
        "bank_complaint_number": "9123456780",
        "bank_replied_on": date(2027, 1, 2),
        "bank_outcome": BankOutcome.REJECTED,
    }
    found = case(*recorded(evidence, payments, Status.FRAUD), **facts)
    draft, _ = save_letter(found, DraftKind.OMBUDSMAN_COMPLAINT, None)
    assert (
        "3. The fraudulent transactions, with my bank's messages and screenshots of them [the "
        "evidence pack: the PDF the app makes when you type /pack]\n"
        "4. [other documents, such as bank statements]"
    ) in draft.body
    assert "acknowledgement number given by the bank: 9123456780" in draft.body
    without = case(**facts)
    draft, _ = save_letter(without, DraftKind.OMBUDSMAN_COMPLAINT, None)
    assert "/pack" not in draft.body
    assert "3. [other documents, such as statements and screenshots]" in draft.body
