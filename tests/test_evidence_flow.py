"""The victim adds SMS and screenshots (evidence_flow.py): a scripted victim answers the app."""

import hashlib
import sqlite3
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fraud_recovery.case_file import render_case_file
from fraud_recovery.commands import HELP, OutboxCommands
from fraud_recovery.evidence import Payment, Status
from fraud_recovery.evidence_flow import FAKE_CREDIT, EvidenceCommands
from fraud_recovery.ocr import Line
from fraud_recovery.regime import IST
from fraud_recovery.store import CaseStore

TODAY = date(2027, 1, 4)
DEBIT_1 = (
    "Rs.9,500.00 debited from a/c **1234 on 26-12-26 to VPA fraud@ybl (UPI Ref No 612345678901)."
)
DEBIT_2 = (
    "Rs.500.00 debited from a/c **1234 on 27-12-26 to VPA fraud@ybl (UPI Ref No 612345678902)."
)
REVERSAL = "Rs 500.00 credited to A/c XX1234 on 28-12-26 as reversal of UPI txn Ref 612345678902"
NO_REF = "Rs 2,000 debited from A/c XX1234 on 26-12-26 to VPA fraud@ybl"


class Victim:
    """Answers the app's prompts in order; input ends when the answers run out."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.asked: list[str] = []
        self.said: list[str] = []

    def ask(self, prompt: str) -> str:
        self.asked.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)

    def say(self, text: str) -> None:
        self.said.append(text)

    @property
    def text(self) -> str:
        return "\n".join(self.said)


@pytest.fixture
def store(tmp_path):
    store = CaseStore(tmp_path / "cases.db")
    yield store
    store.close()


def app(store, tmp_path, *answers, known=None, ocr=None, case_id=None):
    case_id = case_id or store.create_case()
    case, _ = store.load(case_id, TODAY)
    if known:
        case.record(known)
        store._save_facts(case_id, case, "2027-01-04T00:00:00")
    victim = Victim(*answers)
    commands = EvidenceCommands(
        store,
        case_id,
        case,
        victim.ask,
        victim.say,
        ocr=lambda: ocr,
        evidence_dir=tmp_path / "evidence",
    )
    return commands, victim, case


def pasted(*messages: str) -> list[str]:
    """The lines of a paste: the messages with an empty line between them, then "done"."""
    lines: list[str] = []
    for message in messages:
        lines += [*message.splitlines(), ""]
    return [*lines[:-1], "done"]


def statuses(store, case_id) -> list[str]:
    return [r.status for r in store.payments(case_id)]


# ------------------------------------------------------------------ /sms


def test_confirmed_payments_become_the_cases_facts(store, tmp_path):
    commands, victim, case = app(
        store, tmp_path, *pasted(DEBIT_1, DEBIT_2), "yes", "yes", "yes", "yes"
    )
    message = commands.sms("")
    assert statuses(store, commands.case_id) == [Status.FRAUD, Status.FRAUD]
    assert case.known["gross_loss_inr"] == Decimal("10000.00")
    assert (case.known["transaction_date"], case.known["last_transaction_date"]) == (
        date(2026, 12, 26),
        date(2026, 12, 27),
    )
    assert message is not None and "What should I do now?" in message
    assert "612345678901" not in message  # the agent reads the details in the case file
    assert "call 1930 now" in victim.text
    reloaded, _ = store.load(commands.case_id, TODAY)
    assert reloaded.known == case.known
    assert [r.status for r in reloaded.payments] == [Status.FRAUD, Status.FRAUD]
    sources = store._db.execute("SELECT DISTINCT source FROM facts").fetchall()
    assert [row[0] for row in sources] == ["evidence"]


def test_the_victim_sees_every_detail_before_saying_yes(store, tmp_path):
    commands, victim, _ = app(store, tmp_path, *pasted(DEBIT_1), "yes", "yes")
    commands.sms("")
    for shown in (
        "₹9,500 left your account, on 26 Dec 2026",
        "by UPI to fraud@ybl",
        "bank reference 612345678901 (6123 4567 8901)",
        "your account ending 1234",
        "the amount, the date and the reference, digit by digit",
    ):
        assert shown in victim.text


def test_no_1930_reminder_once_it_is_reported(store, tmp_path):
    known = {"reported_to_ncrp_on": date(2026, 12, 26)}
    commands, victim, _ = app(store, tmp_path, *pasted(DEBIT_1), "yes", "yes", known=known)
    commands.sms("")
    assert "1930" not in victim.text


def test_the_count_tells_payments_from_otp_messages(store, tmp_path):
    otp = "482913 is OTP for txn of INR 9500.00 at AMAZON. Do not share."
    commands, victim, _ = app(store, tmp_path, *pasted(DEBIT_1, otp), "no")
    commands.sms("")
    assert "Found 1 payment and 1 OTP message. Let's go through each one." in victim.text


def test_a_payment_that_was_not_the_fraud_changes_nothing(store, tmp_path):
    commands, _, case = app(store, tmp_path, *pasted(DEBIT_1), "no")
    assert commands.sms("") is None
    assert statuses(store, commands.case_id) == [Status.NOT_FRAUD]
    assert case.known == {}


def test_details_read_wrongly_are_not_counted(store, tmp_path):
    commands, victim, case = app(store, tmp_path, *pasted(DEBIT_1), "yes", "no")
    assert commands.sms("") is None
    assert statuses(store, commands.case_id) == [Status.WRONG]
    assert case.known == {}
    assert "Tell the agent the right amount and date" in victim.text


def test_a_different_amount_in_the_case_is_kept_unless_the_victim_chooses(store, tmp_path):
    known = {"transaction_date": date(2026, 12, 26), "gross_loss_inr": Decimal("50000")}
    commands, victim, case = app(store, tmp_path, *pasted(DEBIT_1), "yes", "yes", "2", known=known)
    commands.sms("")
    assert case.known["gross_loss_inr"] == Decimal("50000")
    assert "Your case says amount lost: ₹50,000. The payments you confirmed give ₹9,500" in (
        victim.text
    )


def test_a_kept_amount_below_the_payments_keeps_them_out_of_the_letters(store, tmp_path):
    known = {"transaction_date": date(2026, 12, 26), "gross_loss_inr": Decimal("5000")}
    commands, victim, case = app(store, tmp_path, *pasted(DEBIT_1), "yes", "yes", "2", known=known)
    assert commands.sms("") is not None
    assert case.known["gross_loss_inr"] == Decimal("5000")
    assert (
        "Your letters won't list these payments yet, because the payments you confirmed as the "
        "fraud add up to ₹9,500, more than the ₹5,000 your case says was lost. Tell the agent "
        "what is right, or type /review and the payment's id (like /review p1)"
    ) in victim.text
    assert "These payments are NOT in the letters" in render_case_file(case)


def test_payments_that_fit_say_nothing_about_the_letters(store, tmp_path):
    commands, victim, case = app(store, tmp_path, *pasted(DEBIT_1), "yes", "yes")
    commands.sms("")
    assert "letters" not in victim.text
    assert "The letters list these payments" in render_case_file(case)


def test_the_victim_can_take_the_amount_from_the_payments(store, tmp_path):
    known = {"transaction_date": date(2026, 12, 26), "gross_loss_inr": Decimal("50000")}
    commands, _, case = app(store, tmp_path, *pasted(DEBIT_1), "yes", "yes", "1", known=known)
    commands.sms("")
    assert case.known["gross_loss_inr"] == Decimal("9500.00")
    reloaded, _ = store.load(commands.case_id, TODAY)
    assert reloaded.known["gross_loss_inr"] == Decimal("9500.00")


def test_facts_that_dont_fit_together_are_refused_whole(store, tmp_path):
    known = {"transaction_date": date(2026, 12, 26), "gross_loss_inr": Decimal("100")}
    commands, victim, case = app(store, tmp_path, *pasted(REVERSAL), "yes", "yes", known=known)
    commands.sms("")
    assert "Not saved in your case: the recovered amount can't be more than the loss" in victim.text
    assert "recovered_inr" not in case.known
    assert store.load(commands.case_id, TODAY)[0].known == case.known


def test_money_given_back_is_checked_for_fakes_and_saved(store, tmp_path):
    known = {"transaction_date": date(2026, 12, 27), "gross_loss_inr": Decimal("500")}
    commands, victim, case = app(store, tmp_path, *pasted(REVERSAL), "yes", "yes", known=known)
    assert commands.sms("") is not None
    assert FAKE_CREDIT in victim.text
    assert statuses(store, commands.case_id) == [Status.BACK]
    assert case.known["recovered_inr"] == Decimal("500.00")
    assert case.known["gross_loss_inr"] == Decimal("500")  # unchanged: no debit was added


def test_money_in_that_isnt_from_the_fraud_isnt_counted(store, tmp_path):
    credit = "Rs 10,000 credited to your a/c XX1234 on 26-12-26 by IMPS from A/c XX9999"
    commands, _, case = app(store, tmp_path, *pasted(credit), "no")
    assert commands.sms("") is None
    assert statuses(store, commands.case_id) == [Status.NOT_BACK]
    assert case.known == {}


@pytest.mark.parametrize(
    "text, explained",
    [
        ("482913 is OTP for txn of INR 9500.00 at AMAZON. Do not share.", "Never share an OTP"),
        ("Your UPI txn of Rs 500.00 to x@ybl failed on 26-12-26.", "RBI has separate rules"),
        ("x@ybl has requested money of Rs 5000 from you.", "never enter your UPI PIN to receive"),
        ("Rs 1.5 lakh debited from A/c XX1234 on 26-12-26", "I couldn't read the amount"),
        (
            "Rs 500 debited from A/c XX1234 to x@ybl UPI Ref 612345678901",
            "I couldn't read the date",
        ),
        ("Rs 500 on 26-12-26 UPI Ref 612345678901", "I couldn't read which way the money went"),
    ],
)
def test_what_cant_count_is_explained_and_not_asked_about(store, tmp_path, text, explained):
    commands, victim, case = app(store, tmp_path, *pasted(text))
    assert commands.sms("") is None
    assert explained in victim.text
    assert statuses(store, commands.case_id) == [Status.NOT_COUNTED]
    assert [q for q in victim.asked if q] == []  # nothing asked after the paste
    assert case.known == {}


def test_an_otp_code_is_never_kept(store, tmp_path):
    raw = "Your OTP is 482913 for txn of Rs 500"
    commands, victim, _ = app(store, tmp_path, *pasted(raw))
    commands.sms("")
    [evidence] = store.evidence(commands.case_id)
    assert "482913" not in evidence.text
    # The hash is of the masked text: one of the raw paste could be reversed by trying every code.
    assert evidence.sha256 == hashlib.sha256(evidence.text.encode()).hexdigest()
    assert evidence.sha256 != hashlib.sha256(raw.encode()).hexdigest()
    assert "I removed a code" in victim.text
    dump = "\n".join(store._db.iterdump())
    assert "482913" not in dump


def test_the_same_paste_twice_is_added_once(store, tmp_path):
    commands, victim, _ = app(store, tmp_path, *pasted(DEBIT_1), "no", *pasted(DEBIT_1))
    commands.sms("")
    commands.sms("")
    assert len(store.evidence(commands.case_id)) == 1
    assert "You added this already, as e1" in victim.text


def test_nothing_pasted_adds_nothing(store, tmp_path):
    commands, victim, _ = app(store, tmp_path, "done")
    assert commands.sms("") is None
    assert "Nothing was pasted" in victim.text and store.evidence(commands.case_id) == []


def test_text_without_payments_is_not_kept(store, tmp_path):
    commands, victim, _ = app(store, tmp_path, "Happy new year from your bank!", "done")
    assert commands.sms("") is None
    assert "I found no payment" in victim.text and store.evidence(commands.case_id) == []


def test_a_paste_too_long_is_refused(store, tmp_path, monkeypatch):
    monkeypatch.setattr("fraud_recovery.evidence_flow.MAX_PASTE", 50)
    commands, victim, _ = app(store, tmp_path, DEBIT_1, "done")
    assert commands.sms("") is None
    assert "more than the app reads at once" in victim.text
    assert store.evidence(commands.case_id) == []


def test_input_ending_ends_the_paste(store, tmp_path):
    commands, _, _ = app(store, tmp_path, DEBIT_1)  # no "done", then input ends
    assert commands.sms("") is None
    assert statuses(store, commands.case_id) == [Status.FOUND]  # waits for /review


# ------------------------------------------------------------------ the same payment twice


def test_a_payment_already_added_is_not_counted_twice(store, tmp_path):
    shown_again = DEBIT_1.replace("Rs.9,500.00", "INR 9500.00")
    commands, victim, case = app(
        store, tmp_path, *pasted(DEBIT_1), "yes", "yes", *pasted(shown_again)
    )
    commands.sms("")
    assert commands.sms("") is None
    assert statuses(store, commands.case_id) == [Status.FRAUD, Status.SAME]
    assert store.payments(commands.case_id)[1].same_as == "p1"
    assert "This is p1 again" in victim.text
    assert case.known["gross_loss_inr"] == Decimal("9500.00")


def test_the_same_reference_with_another_amount_is_a_misreading(store, tmp_path):
    misread = DEBIT_1.replace("9,500.00", "9,800.00")
    commands, victim, case = app(store, tmp_path, *pasted(DEBIT_1), "yes", "yes", *pasted(misread))
    commands.sms("")
    commands.sms("")
    assert statuses(store, commands.case_id) == [Status.FRAUD, Status.NOT_COUNTED]
    assert "a different amount (₹9,800 here, ₹9,500 there)" in victim.text
    assert "/review p1" in victim.text
    assert case.known["gross_loss_inr"] == Decimal("9500.00")


def test_a_payment_read_wrongly_before_doesnt_stop_a_new_one(store, tmp_path):
    shown_again = DEBIT_1.replace("Rs.9,500.00", "INR 9500.00")
    answers = [*pasted(DEBIT_1), "yes", "no", *pasted(shown_again), "yes", "yes"]
    commands, _, case = app(store, tmp_path, *answers)
    commands.sms("")
    commands.sms("")
    assert statuses(store, commands.case_id) == [Status.WRONG, Status.FRAUD]
    assert case.known["gross_loss_inr"] == Decimal("9500.00")


def test_without_a_reference_the_victim_says_whether_it_is_the_same(store, tmp_path):
    commands, victim, case = app(
        store, tmp_path, *pasted(NO_REF), "yes", "yes", *pasted(NO_REF + " UPI"), "yes"
    )
    commands.sms("")
    commands.sms("")
    assert "If the money was taken twice, say no" in victim.asked[-1]
    assert statuses(store, commands.case_id) == [Status.FRAUD, Status.SAME]
    assert case.known["gross_loss_inr"] == Decimal("2000")


def test_the_same_amount_taken_twice_counts_twice(store, tmp_path):
    answers = [*pasted(NO_REF), "yes", "yes", *pasted(NO_REF + " UPI"), "no", "yes", "yes"]
    commands, _, case = app(store, tmp_path, *answers)
    commands.sms("")
    commands.sms("")
    assert statuses(store, commands.case_id) == [Status.FRAUD, Status.FRAUD]
    assert case.known["gross_loss_inr"] == Decimal("4000")


# ------------------------------------------------------------------ stopping and coming back


def test_a_question_instead_of_an_answer_goes_to_the_agent(store, tmp_path):
    commands, victim, case = app(
        store, tmp_path, *pasted(DEBIT_1, DEBIT_2), "yes", "yes", "what is a UTR?"
    )
    assert commands.sms("") == "what is a UTR?"
    assert statuses(store, commands.case_id) == [Status.FRAUD, Status.FOUND]
    assert case.known == {}  # facts change only once the review is finished
    assert "type /review to go on" in victim.text
    assert [r.status for r in case.payments] == [Status.FRAUD, Status.FOUND]


def test_review_goes_on_with_what_is_waiting(store, tmp_path):
    commands, _, case = app(store, tmp_path, *pasted(DEBIT_1, DEBIT_2), "yes", "yes", "wait")
    commands.sms("")
    commands.ask = Victim("yes", "yes").ask
    assert commands.review("") is not None
    assert statuses(store, commands.case_id) == [Status.FRAUD, Status.FRAUD]
    assert case.known["gross_loss_inr"] == Decimal("10000.00")


def test_nothing_waiting_to_review(store, tmp_path):
    commands, victim, _ = app(store, tmp_path)
    assert commands.review("") is None
    assert "No payment is waiting" in victim.text


def test_review_of_an_unknown_payment(store, tmp_path):
    commands, victim, _ = app(store, tmp_path)
    assert commands.review("p9") is None
    assert "There is no payment 'p9'" in victim.text


def test_a_payment_can_be_checked_again(store, tmp_path):
    commands, victim, case = app(
        store, tmp_path, *pasted(DEBIT_1, DEBIT_2), "yes", "yes", "yes", "yes"
    )
    commands.sms("")
    commands.ask = Victim("no").ask  # nothing else asked: the facts came from the payments
    commands.review("P2")
    assert statuses(store, commands.case_id) == [Status.FRAUD, Status.NOT_FRAUD]
    assert case.known["gross_loss_inr"] == Decimal("9500.00")
    assert "last_transaction_date" not in case.known  # what is left was taken on one day
    assert "saved in your case: amount lost: ₹9,500. removed: last day of the fraud" in victim.text
    assert store.load(commands.case_id, TODAY)[0].known == case.known


def test_when_no_payment_counts_any_more_the_facts_stay_and_the_victim_is_told(store, tmp_path):
    commands, victim, case = app(store, tmp_path, *pasted(DEBIT_1), "yes", "yes")
    commands.sms("")
    commands.ask = Victim("no").ask
    assert commands.review("p1") is None
    assert case.known["gross_loss_inr"] == Decimal("9500.00")
    assert "Your case still says date of the fraud, amount lost, which the payments" in victim.text


# ------------------------------------------------------------------ /screenshot


def fake_ocr(*lines: str):
    """Each line on its own row, 40 pixels apart: one block."""

    def read(_: np.ndarray) -> list[Line]:
        return [
            Line(text, (10, 10 + 40 * i, 400, 40 + 40 * i), 0.99) for i, text in enumerate(lines)
        ]

    return read


@pytest.fixture
def shot(tmp_path):
    path = tmp_path / "shot.png"
    Image.new("RGB", (500, 400), "white").save(path)
    return path


SCREEN = ("Rs.700.00 debited from A/c 50100123456789 on", "26-12-26 UPI Ref 612345678902")


def test_a_screenshot_is_read_and_its_copy_kept(store, tmp_path, shot):
    commands, victim, case = app(store, tmp_path, "yes", "yes", "yes", ocr=fake_ocr(*SCREEN))
    assert commands.screenshot(f'"{shot}"') is not None  # quotes, as a dragged file gets
    [evidence] = store.evidence(commands.case_id)
    assert evidence.kind == "screenshot" and "50100123456789" not in evidence.text
    assert evidence.image_path is not None
    copy = Image.open(evidence.image_path)
    assert (np.asarray(copy)[15:35, 20:390] == 0).all()  # the full account number's row
    assert (np.asarray(copy)[55:75, 20:390] == 255).all()
    assert "1 line(s) blacked out" in victim.text
    assert case.known["gross_loss_inr"] == Decimal("700.00")
    assert "on this computer: it isn't sent anywhere" in victim.text


def test_a_screenshot_someone_sent_is_not_read(store, tmp_path, shot):
    def no_ocr():
        raise AssertionError("must not be read")

    commands, victim, _ = app(store, tmp_path, "no")
    commands.ocr = no_ocr
    assert commands.screenshot(str(shot)) is None
    assert "a screenshot someone sends can be fake" in victim.text
    assert store.evidence(commands.case_id) == []


def test_another_answer_about_the_screenshot_goes_to_the_agent(store, tmp_path, shot):
    commands, _, _ = app(store, tmp_path, "whose phone?")
    assert commands.screenshot(str(shot)) == "whose phone?"
    assert store.evidence(commands.case_id) == []


def test_a_screenshot_added_twice_is_added_once(store, tmp_path, shot):
    commands, victim, _ = app(store, tmp_path, "yes", "no", ocr=fake_ocr(*SCREEN))
    commands.screenshot(str(shot))
    commands.screenshot(str(shot))
    assert len(store.evidence(commands.case_id)) == 1
    assert "You added this already, as e1" in victim.text


def test_a_file_that_isnt_a_screenshot_is_refused(store, tmp_path):
    commands, victim, _ = app(store, tmp_path)
    assert commands.screenshot(str(tmp_path / "none.png")) is None
    assert "Not added: there is no file" in victim.text
    assert commands.screenshot("") is None
    assert "/screenshot C:\\Users\\you\\Pictures\\payment.png" in victim.text


def test_a_failing_ocr_doesnt_end_the_chat(store, tmp_path, shot):
    def broken(_):
        raise RuntimeError("onnx")

    commands, victim, _ = app(store, tmp_path, "yes", ocr=broken)
    assert commands.screenshot(str(shot)) is None
    assert "couldn't read the screenshot" in victim.text


def test_unclear_lines_are_pointed_out(store, tmp_path, shot):
    def unsure(_):
        return [Line(SCREEN[0], (10, 10, 400, 40), 0.5), Line(SCREEN[1], (10, 50, 400, 80), 0.99)]

    commands, victim, _ = app(store, tmp_path, "yes", "no", ocr=unsure)
    commands.screenshot(str(shot))
    assert "1 line(s) were hard to read" in victim.text


# ------------------------------------------------------------------ /evidence, the case file


def test_the_list_shows_each_payment_and_what_was_decided(store, tmp_path):
    commands, victim, _ = app(store, tmp_path, *pasted(DEBIT_1, DEBIT_2), "yes", "yes", "stop")
    commands.list_evidence("")
    assert "Nothing added yet" in victim.text
    commands.sms("")
    victim.said.clear()
    commands.list_evidence("")
    assert "e1  SMS, added" in victim.text
    assert "p1  ₹9,500 left your account, on 26 Dec 2026, reference 612345678901: part of" in (
        victim.text
    )
    assert "p2  ₹500 left your account, on 27 Dec 2026, reference 612345678902: not checked" in (
        victim.text
    )
    assert "Still to check: p2" in victim.text


def test_the_case_file_shows_confirmed_payments_without_the_other_side(store, tmp_path):
    commands, _, case = app(store, tmp_path, *pasted(DEBIT_1, DEBIT_2), "yes", "yes", "stop")
    commands.sms("")
    shown = render_case_file(case)
    assert (
        "- p1: ₹9,500 taken by the fraud on 26 Dec 2026, by UPI, bank reference 612345678901"
        in (shown)
    )
    assert "haven't checked yet: 1" in shown
    assert "- p2" not in shown  # not checked, so not listed as a payment
    assert "fraud@ybl" not in shown


def test_the_outbox_commands_pass_evidence_commands_on(store, tmp_path):
    commands, victim, case = app(store, tmp_path, *pasted(DEBIT_1), "no")
    outbox = OutboxCommands(
        store, commands.case_id, case, victim.ask, victim.say, more=commands.commands
    )
    outbox("/sms")
    assert statuses(store, commands.case_id) == [Status.NOT_FRAUD]
    assert "/screenshot F" in HELP and "/review" in HELP


# ------------------------------------------------------------------ /pack


def confirmed(store, tmp_path, *texts: str):
    """The victim pastes these messages and confirms each payment in them."""
    commands, victim, case = app(store, tmp_path, *pasted(*texts), *["yes", "yes"] * len(texts))
    commands.sms("")
    commands.now = lambda: datetime(2027, 1, 4, 10, 0, tzinfo=IST)
    victim.said.clear()
    return commands, victim, case


def test_pack_saves_the_pdf_and_tells_the_victim_what_to_do_with_it(store, tmp_path):
    commands, victim, _ = confirmed(store, tmp_path, DEBIT_1, DEBIT_2)
    assert commands.pack("") is None  # the agent hears nothing: it is all here
    path = tmp_path / "evidence" / f"{commands.case_id}-evidence-pack.pdf"
    assert path.read_bytes().startswith(b"%PDF-")
    assert not list(path.parent.glob("*.part"))
    assert f"Evidence pack saved: {path} (" in victim.text
    assert "It has 2 payments and 2 messages from your bank." in victim.text
    for advice in (
        "Open it and check it before you send it.",
        "attach it to your complaint to the bank, to the RBI Ombudsman, and to the police or "
        "cybercrime.gov.in",
        "Keep the original messages and screenshots on your phone, and don't delete them",
        "type /pack again for a new one",
    ):
        assert advice in victim.text
    assert "larger than" not in victim.text and "Note:" not in victim.text


def test_pack_again_replaces_the_old_one(store, tmp_path):
    commands, victim, _ = confirmed(store, tmp_path, DEBIT_1)
    commands.pack("")
    path = tmp_path / "evidence" / f"{commands.case_id}-evidence-pack.pdf"
    first = path.read_bytes()
    victim.answers += [*pasted(DEBIT_2), "yes", "yes"]
    commands.sms("")
    commands.pack("")
    assert path.read_bytes() != first
    assert "It has 2 payments" in victim.text
    assert len(list(path.parent.iterdir())) == 1


def test_pack_names_a_screenshot(store, tmp_path, shot):
    commands, victim, _ = app(store, tmp_path, "yes", "yes", "yes", ocr=fake_ocr(*SCREEN))
    commands.screenshot(str(shot))
    commands.pack("")
    assert "It has 1 payment and 1 screenshot." in victim.text


def test_no_pack_without_confirmed_payments(store, tmp_path):
    commands, victim, _ = app(store, tmp_path, *pasted(DEBIT_1), "no")
    commands.sms("")
    commands.pack("")
    assert "No evidence pack made: there is no confirmed payment yet." in victim.text
    assert not (tmp_path / "evidence").exists()


def test_no_pack_that_disagrees_with_the_case(store, tmp_path):
    known = {"transaction_date": date(2026, 12, 26), "gross_loss_inr": Decimal("100")}
    commands, victim, _ = app(store, tmp_path, *pasted(DEBIT_1), "yes", "yes", "2", known=known)
    commands.sms("")
    commands.pack("")
    assert "No evidence pack made: it would disagree with your case: the payments" in victim.text


def test_pack_uses_the_payments_as_they_are_now(store, tmp_path):
    commands, victim, case = confirmed(store, tmp_path, DEBIT_1)
    case.payments.clear()  # as if the case in memory were behind the store
    commands.pack("")
    assert "It has 1 payment" in victim.text


def test_a_pack_that_cant_be_saved_leaves_nothing_behind(store, tmp_path, monkeypatch):
    commands, victim, _ = confirmed(store, tmp_path, DEBIT_1)

    def locked(self, target):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "replace", locked)
    commands.pack("")
    assert "The evidence pack couldn't be saved at" in victim.text
    assert "If it is open in another program, close it, then type /pack again." in victim.text
    assert list((tmp_path / "evidence").iterdir()) == []


def test_a_large_pack_and_the_packs_notes_are_told(store, tmp_path, monkeypatch, shot):
    commands, victim, _ = app(store, tmp_path, "yes", "yes", "yes", ocr=fake_ocr(*SCREEN))
    commands.screenshot(str(shot))
    Path(commands.store.evidence(commands.case_id)[0].image_path).unlink()
    monkeypatch.setattr("fraud_recovery.evidence_flow.MAX_ATTACHMENT", 10)
    commands.pack("")
    assert "It is larger than 1 KB, more than some complaint websites take" in victim.text
    assert "Note: the app's copy of screenshot 1 is missing" in victim.text


def test_pack_is_a_command_and_is_suggested(store, tmp_path):
    commands, victim, case = app(store, tmp_path, *pasted(DEBIT_1), "yes", "yes")
    commands.sms("")
    assert "Type /pack to make your evidence pack" in victim.text
    assert "/pack" in HELP
    outbox = OutboxCommands(
        store, commands.case_id, case, victim.ask, victim.say, more=commands.commands
    )
    outbox("/pack")
    assert "Evidence pack saved" in victim.text
    assert "make an evidence pack of them with /pack" in render_case_file(case)


def test_pack_isnt_suggested_when_nothing_was_confirmed(store, tmp_path):
    commands, victim, _ = app(store, tmp_path, *pasted(DEBIT_1), "no")
    commands.sms("")
    assert "/pack" not in victim.text


# ------------------------------------------------------------------ the store


def test_payment_ids_run_across_evidence(store):
    case_id = store.create_case()
    one = Payment(amount=Decimal("1"))
    _, first = store.add_evidence(case_id, "sms", "a", "text", [one, one])
    evidence, second = store.add_evidence(case_id, "sms", "b", "text", [one])
    assert [r.id for r in first + second] == ["p1", "p2", "p3"]
    assert (evidence.id, second[0].evidence) == ("e2", "e2")
    events = [e.kind for e in store.events(case_id)]
    assert events.count("evidence_added") == 2


def test_the_store_refuses_bad_evidence(store):
    case_id = store.create_case()
    with pytest.raises(ValueError, match="unknown kind"):
        store.add_evidence(case_id, "email", "a", "text", [])
    with pytest.raises(ValueError, match="one status for each payment"):
        store.add_evidence(case_id, "sms", "a", "text", [Payment()], statuses=[])
    _, [record] = store.add_evidence(case_id, "sms", "a", "text", [Payment()])
    with pytest.raises(ValueError, match="names which one"):
        store.decide_payment(case_id, record.id, Status.SAME)
    with pytest.raises(ValueError, match="names which one"):
        store.decide_payment(case_id, record.id, Status.FRAUD, same_as="p1")
    with pytest.raises(KeyError, match="no payment 'p9'"):
        store.decide_payment(case_id, "p9", Status.FRAUD)
    assert store.payments(case_id)[0].status is Status.FOUND


def test_a_payments_data_never_changes_only_its_status(store):
    case_id = store.create_case()
    payment = Payment(amount=Decimal("9500.00"), reference="612345678901")
    _, [record] = store.add_evidence(case_id, "sms", "a", "text", [payment])
    decided = store.decide_payment(case_id, record.id, Status.FRAUD)
    assert (decided.payment, decided.status) == (payment, Status.FRAUD)
    [event] = [e for e in store.events(case_id) if e.kind == "payment_decided"]
    assert event.data == {"id": "p1", "status": "fraud", "same_as": None}


def test_a_payment_must_belong_to_evidence_in_the_case(store):
    case_id = store.create_case()
    with pytest.raises(sqlite3.IntegrityError):
        store._db.execute(
            "INSERT INTO payments (case_id, id, evidence_id, data_json, status)"
            " VALUES (?, 'p1', 'e9', '{}', 'found')",
            (case_id,),
        )
