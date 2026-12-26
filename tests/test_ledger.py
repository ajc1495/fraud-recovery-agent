"""The payments the victim confirmed, in the letters (ledger.py): listed only when they fit the
case's facts, with the bank's references let through the output gate as exact values only."""

from datetime import date, time
from decimal import Decimal

import pytest

from fraud_recovery.case import Case
from fraud_recovery.case_file import render_case_file
from fraud_recovery.confirm import letter_is_current, says_the_same
from fraud_recovery.deadlines import BankOutcome, MoneyLeft
from fraud_recovery.drafting import save_letter, stale, write
from fraud_recovery.evidence import Kind, Payment, Rail, Recorded, Status
from fraud_recovery.ledger import (
    MAX_LISTED,
    clock,
    disagreements,
    entry_line,
    fits_a_letter,
    for_letters,
    for_pack,
    ledger,
    letters_problems,
    too_many,
)
from fraud_recovery.letters import (
    CantDraft,
    bank_complaint_of,
    save_bank_complaint,
    transaction_lines,
)
from fraud_recovery.outbox import DraftKind, blanks
from fraud_recovery.safety import check_account, without_values
from fraud_recovery.story import check_story

DAY = date(2027, 1, 3)
OMBUDSMAN = DraftKind.OMBUDSMAN_COMPLAINT


def paid(
    pid: str = "p1",
    amount: str | None = "9500",
    on: date | None = DAY,
    status: Status = Status.FRAUD,
    **details,
) -> Recorded:
    """A payment the victim decided about; by default a UPI debit they confirmed as the fraud."""
    fields = {
        "kind": Kind.DEBIT,
        "rail": Rail.UPI,
        "reference": "712345678901",
        "other_upi": "fraud@ybl",
        "account": "1234",
        **details,
    }
    payment = Payment(amount=Decimal(amount) if amount else None, on=on, **fields)
    return Recorded(id=pid, evidence="e1", payment=payment, status=status)


def back(pid: str = "p9", amount: str = "500", **details) -> Recorded:
    fields = {"kind": Kind.REVERSAL, "reference": "712345678902", "other_upi": None, **details}
    return paid(pid, amount, date(2027, 1, 5), Status.BACK, **fields)


def case(*payments: Recorded, today: date = date(2027, 2, 10), **known) -> Case:
    """₹40,000 taken on 3 Jan 2027, reported on 4 Jan, rejected by the bank on 1 Feb; and the
    confirmed payments given."""
    found = Case(today=today)
    found.record(
        {
            "transaction_date": DAY,
            "gross_loss_inr": Decimal(40_000),
            "reported_to_bank_on": date(2027, 1, 4),
            "bank_complaint_number": "HD123456",
            "bank_replied_on": date(2027, 2, 1),
            "bank_outcome": BankOutcome.REJECTED,
            **known,
        }
    )
    found.payments = list(payments)
    return found


# ------------------------------------------------------------------ what is in the ledger


@pytest.mark.parametrize(
    "status",
    [
        Status.FOUND,
        Status.NOT_FRAUD,
        Status.WRONG,
        Status.NOT_BACK,
        Status.NOT_COUNTED,
        Status.SAME,
    ],
)
def test_only_payments_confirmed_as_fraud_or_money_back_are_listed(status):
    assert ledger([paid(status=status)]) is None
    found = ledger([paid("p1"), paid("p2", status=status), back("p3")])
    assert found is not None
    assert [e.id for e in found.taken] == ["p1"]
    assert [e.id for e in found.back] == ["p3"]


def test_entries_are_in_time_order_then_by_number():
    found = ledger(
        [
            paid("p1", on=date(2027, 1, 4)),
            paid("p10", at=time(9, 0)),
            paid("p2", at=time(9, 0)),
            paid("p3", at=time(8, 59)),
            paid("p4"),  # no time: first on its day
        ]
    )
    assert found is not None
    assert [e.id for e in found.taken] == ["p4", "p3", "p2", "p10", "p1"]


def test_a_confirmed_payment_with_no_amount_or_date_stops_the_list():
    for broken in (paid("p2", amount=None), paid("p2", on=None)):
        found = ledger([paid("p1"), broken])
        assert found is not None and found.unusable == ("p2",)
        assert disagreements(found, {}) == [
            "payment p2 has no amount or date, so it can't be listed"
        ]
    assert for_letters(case(paid("p1"), paid("p2", amount=None))) is None


def test_the_values_let_through_are_references_and_receivers_only():
    found = ledger(
        [
            paid("p1", other_account="5678", app_id="T2701031234"),
            back("p2", other_upi="9876543210@ybl"),
            paid("p3", status=Status.NOT_FRAUD, reference="799999999999", other_upi="mine@ok"),
        ]
    )
    assert found is not None
    assert found.values() == {"712345678901", "fraud@ybl", "712345678902", "9876543210@ybl"}


# ------------------------------------------------------------------ do they fit the case?


def test_payments_fit_when_they_add_up_to_no_more_than_the_loss():
    found = ledger([paid("p1", "30000"), paid("p2", "10000")])
    assert found is not None
    assert disagreements(found, {"gross_loss_inr": Decimal(40_000)}) == []
    assert disagreements(found, {"gross_loss_inr": Decimal(50_000)}) == []
    assert disagreements(found, {"gross_loss_inr": Decimal("39999.99")}) == [
        "the payments you confirmed as the fraud add up to ₹40,000, more than the ₹39,999.99 "
        "your case says was lost"
    ]
    assert disagreements(found, {}) == []  # no amount saved yet: the letter has a [blank]


def test_money_back_cant_be_more_than_the_case_says_came_back():
    found = ledger([back("p1", "500"), back("p2", "250.50")])
    assert found is not None
    assert disagreements(found, {"recovered_inr": Decimal("750.50")}) == []
    assert disagreements(found, {}) == []
    assert disagreements(found, {"recovered_inr": Decimal(0)}) == [
        "the money back you confirmed adds up to ₹750.50, more than the ₹0 your case says came back"
    ]


def test_each_payment_must_be_on_a_day_of_the_fraud():
    found = ledger([paid("p1", on=date(2027, 1, 3)), paid("p2", "100", on=date(2027, 1, 5))])
    assert found is not None
    assert disagreements(found, {"transaction_date": DAY}) == [
        "payment p2 is dated 5 Jan 2027, and your case says the fraud was on 3 Jan 2027"
    ]
    span = {"transaction_date": DAY, "last_transaction_date": date(2027, 1, 5)}
    assert disagreements(found, span) == []  # both ends count
    later = {"transaction_date": date(2027, 1, 4), "last_transaction_date": date(2027, 1, 5)}
    assert disagreements(found, later) == [
        "payment p1 is dated 3 Jan 2027, and your case says the fraud was on 4 Jan 2027 to "
        "5 Jan 2027"
    ]
    refund = ledger([back("p3")])  # money back comes later: its day isn't checked
    assert refund is not None and disagreements(refund, {"transaction_date": DAY}) == []


def test_a_credit_card_payment_disagrees_with_a_case_marked_not_a_credit_card():
    found = ledger([paid(rail=Rail.CARD, card="4321", credit_card=True, reference=None)])
    assert found is not None
    assert disagreements(found, {"credit_card": False}) == [
        "payment p1 was made with a credit card, and your case says no credit card was used"
    ]
    assert disagreements(found, {}) == []
    assert disagreements(found, {"credit_card": True}) == []


# ------------------------------------------------------------------ the lines a letter shows


def test_a_payment_line_has_time_rail_receiver_and_the_banks_reference():
    assert entry_line(ledger([paid(at=time(22, 42))]).taken[0]) == (  # type: ignore[union-attr]
        "3 Jan 2027 at 10:42 PM: ₹9,500 by UPI to fraud@ybl, UTR 712345678901"
    )
    assert clock(time(9, 5)) == "9:05 AM" and clock(time(0, 30)) == "12:30 AM"


@pytest.mark.parametrize(
    ("details", "line"),
    [
        (
            {"rail": Rail.NEFT, "reference": "HDFCN52027010312345678", "other_upi": None},
            "3 Jan 2027: ₹9,500 by NEFT, UTR HDFCN52027010312345678",
        ),
        (
            {"reference": None, "other_upi": None, "other_account": "5678"},
            "3 Jan 2027: ₹9,500 by UPI to account ending 5678, UTR [from your bank statement or "
            "app]",
        ),
        (
            {"rail": Rail.CARD, "card": "4321", "credit_card": False, "reference": None},
            "3 Jan 2027: ₹9,500 by debit card ending 4321 to fraud@ybl, reference [from your "
            "card statement or app]",
        ),
        (
            {"rail": None, "card": "4321", "credit_card": True, "other_upi": None},
            "3 Jan 2027: ₹9,500 by credit card ending 4321, reference 712345678901",
        ),
        (
            {"rail": None, "other_upi": None, "card": "4321", "reference": None},
            "3 Jan 2027: ₹9,500 by card ending 4321, reference [from your card statement or app]",
        ),
    ],
)
def test_payment_lines_name_each_rail_as_banks_do(details, line):
    found = ledger([paid(**details)])
    assert found is not None and entry_line(found.taken[0]) == line


def test_money_back_lines_say_where_it_came_from():
    found = ledger([back("p1", other_upi="fraud@ybl"), back("p2", kind=Kind.CREDIT)])
    assert found is not None
    assert [entry_line(e) for e in found.back] == [
        "5 Jan 2027: ₹500 reversed or refunded by UPI from fraud@ybl, UTR 712345678902",
        "5 Jan 2027: ₹500 by UPI, UTR 712345678902",
    ]


def test_the_letter_lists_the_payments_and_leaves_a_blank_for_the_rest():
    known = {"transaction_date": DAY, "gross_loss_inr": Decimal(40_000)}
    found = ledger([paid("p1", "30000", at=time(10, 0)), paid("p2", "9000.50")])
    lines = transaction_lines(known, found=found)
    assert lines == [
        "Account number: [your account number, ending 1234]",
        "Date of the fraudulent transaction: 3 Jan 2027",
        "Amount lost: ₹40,000",
        "The fraudulent transactions, from my bank's messages:",
        "1. 3 Jan 2027: ₹9,000.50 by UPI to fraud@ybl, UTR 712345678901",
        "2. 3 Jan 2027 at 10:00 AM: ₹30,000 by UPI to fraud@ybl, UTR 712345678901",
        "Other fraudulent transactions: [date, amount and UTR of each, from your bank statement "
        "or app]",
    ]
    assert all(len(blank) <= 80 for blank in blanks("\n".join(lines)))


def test_no_blank_for_other_payments_when_they_add_up_to_the_loss_or_it_isnt_known():
    found = ledger([paid("p1", "40000")])
    exact = transaction_lines({"gross_loss_inr": Decimal(40_000)}, found=found)
    unknown = transaction_lines({}, found=found)
    for lines in (exact, unknown):
        assert not any(line.startswith("Other fraudulent") for line in lines)
        assert not any(line.startswith("Transaction reference") for line in lines)
    assert "Amount lost: [amount lost]" in unknown


def test_money_back_alone_keeps_the_reference_blank_and_lists_the_refund():
    known = {"gross_loss_inr": Decimal(40_000), "recovered_inr": Decimal(500)}
    lines = transaction_lines(known, found=ledger([back("p1")]))
    assert lines[-4:] == [
        "Amount already returned to me: ₹500",
        "Transaction reference (UTR): [UTR, from your bank statement or app]",
        "Money returned to me, from my bank's messages:",
        "1. 5 Jan 2027: ₹500 reversed or refunded by UPI, UTR 712345678902",
    ]


def test_the_account_or_card_ending_is_given_only_when_all_payments_show_the_same():
    two = ledger([paid("p1"), paid("p2", account="9999")])
    none = ledger([paid("p1", account=None)])
    for found in (two, none):
        assert transaction_lines({}, found=found)[0] == "Account number: [your account number]"
    card = {"rail": Rail.CARD, "card": "4321", "credit_card": True, "reference": None}
    one_card = ledger([paid("p1", **card), paid("p2", **card)])
    assert transaction_lines({"credit_card": True}, found=one_card)[0] == "Card: ending 4321"
    two_cards = ledger([paid("p1", **card), paid("p2", **{**card, "card": "8765"})])
    assert transaction_lines({"credit_card": True}, found=two_cards)[0] == (
        "Card: [last 4 digits of your card]"
    )


# ------------------------------------------------------------------ in the letters


def test_the_bank_complaint_lists_payments_only_when_they_fit():
    fits = case(paid("p1"), back("p2"), recovered_inr=Decimal(500))
    body = bank_complaint_of(fits)[1]
    assert "1. 3 Jan 2027: ₹9,500 by UPI to fraud@ybl, UTR 712345678901" in body
    assert "Money returned to me, from my bank's messages:" in body
    assert letters_problems(fits) == []

    too_much = case(paid("p1", "50000"))
    body = bank_complaint_of(too_much)[1]
    assert "712345678901" not in body and "fraud@ybl" not in body
    assert "Transaction reference (UTR): [UTR, from your bank statement or app]" in body
    assert letters_problems(too_much) == [
        "the payments you confirmed as the fraud add up to ₹50,000, more than the ₹40,000 your "
        "case says was lost"
    ]


def test_the_case_file_tells_the_agent_whether_the_letters_list_the_payments():
    assert "The letters list these payments, with their bank references." in render_case_file(
        case(paid("p1"))
    )
    text = render_case_file(case(paid("p1", on=date(2027, 1, 9))))
    assert "These payments are NOT in the letters" in text
    assert "payment p1 is dated 9 Jan 2027, and your case says the fraud was on 3 Jan 2027" in text
    assert "letters" not in render_case_file(case()).split("Payments")[-1]  # no payments: no line


def test_a_reference_shaped_like_a_phone_number_doesnt_stop_the_ombudsman_letter():
    # A UPI reference can start with 91 and then 6 to 9: the gate reads that as a +91 mobile
    # number. So can a UPI ID made of a mobile number, which fraudsters use a lot.
    risky = paid("p1", reference="916234567890", other_upi="9876543210@ybl")
    draft, _ = save_letter(case(risky), OMBUDSMAN, None)
    assert "₹9,500 by UPI to 9876543210@ybl, UTR 916234567890" in draft.body
    assert "b) Account or card: [your account number, ending 1234]" in draft.body
    # Without the exception, the same letter would have been refused.
    assert check_account(draft.body) != []
    assert check_account(draft.body, {"916234567890", "9876543210@ybl"}) == []


def test_the_exception_is_for_whole_exact_values_only():
    allowed = {"916234567890", "9876543210@ybl"}
    assert check_account("Call 919876543210 now", allowed) != []
    assert without_values("19876543210@ybl 9876543210@ybl.in x9876543210@ybl", allowed) == (
        "19876543210@ybl 9876543210@ybl.in x9876543210@ybl"
    )
    assert without_values("UTR 916234567890. To 9876543210@ybl, then", allowed) == (
        "UTR (checked). To (checked), then"
    )
    assert without_values("9162345678901", allowed) == "9162345678901"


def test_a_complaint_number_shaped_like_a_phone_number_doesnt_stop_the_letters():
    # Found by probing: a bank's ticket number can be 10 digits starting 6 to 9, and the
    # Ombudsman complaint and the reply to the bank state it; both used to be refused.
    numbered = case(bank_complaint_number="9123456780")
    for kind in (OMBUDSMAN, DraftKind.REPLY_TO_BANK):
        draft, _ = save_letter(numbered, kind, None)
        assert "9123456780" in draft.body
        assert check_account(draft.body) != []  # without the exception


def test_the_exception_never_lets_a_secret_through():
    # The complaint number is a fact the model can record: it is let past the contact check
    # only. A "number" that is a code is still caught, in a letter and anywhere else.
    assert check_account("complaint number OTP 482913", {"OTP 482913"}) != []
    with pytest.raises(CantDraft, match="looks like a secret"):
        save_letter(case(bank_complaint_number="OTP 482913"), OMBUDSMAN, None)


def test_the_models_story_gets_no_exception_for_contacts():
    found = case(paid("p1", other_upi="9876543210@ybl"))
    story = "He told me to pay 9876543210@ybl to keep my account open, and I did it at once."
    assert any("phone number" in problem for problem in check_story(story, found))


def test_a_story_may_use_the_confirmed_payments_numbers_when_the_letter_lists_them():
    story = "A man called at 10:42 PM. ₹9,500 left my account by UPI, UTR 712345678901, that night."
    fits = case(paid("p1", at=time(22, 42)))
    assert check_story(story, fits) == []
    misfit = case(paid("p1", "50000", at=time(22, 42)))
    assert any("aren't in the case file" in problem for problem in check_story(story, misfit))


def test_a_saved_letter_is_out_of_date_once_a_payment_is_confirmed():
    found = case()
    draft, _ = save_letter(found, OMBUDSMAN, None)
    assert stale(found, draft) is None
    found.payments = [paid("p1")]
    assert stale(found, draft) == "the facts changed; draft it again with draft_letter"
    assert "UTR 712345678901" in write(found, OMBUDSMAN)[1]


# ------------------------------------------------------------------ room in a letter


def long_line(pid: str, status: Status = Status.FRAUD, amount: str = "10000000.99") -> Recorded:
    """A payment whose line is about as long as one can be: a crore, a time, a credit card,
    the longest kind of reference and a long UPI ID."""
    return paid(
        pid,
        amount,
        date(2027, 1, 9),
        status,
        at=time(12, 59),
        rail=None,
        card="4321",
        credit_card=True,
        kind=Kind.REVERSAL if status is Status.BACK else Kind.DEBIT,
        reference="HDFCN52027010312345678",
        other_upi="averyveryverylongupiname.1234567890@okhdfcbank",
    )


def full_list(amount: str) -> list[Recorded]:
    """As many long payments as a letter has room for, one in four of them money back."""
    entries: list[Recorded] = []
    for i in range(1, 40):
        status = Status.BACK if i % 4 == 0 else Status.FRAUD
        more = [*entries, long_line(f"p{i}", status, amount)]
        found = ledger(more)
        if found is None or not fits_a_letter(found):
            break
        entries = more
    return entries


def worst_case(entries: list[Recorded]) -> Case:
    """Every fact a letter can state, at its longest, with these payments."""
    found = ledger(entries)
    assert found is not None
    worst = case(
        *entries,
        bank_complaint_number="X" * 64,
        last_transaction_date=date(2027, 1, 9),
        gross_loss_inr=found.total_taken + Decimal("0.01"),  # so "Other ..." is there too
        recovered_inr=found.total_back,
        reported_to_ncrp_on=DAY,
        credit_card=True,
        bank_outcome=BankOutcome.PARTIAL_REFUND,
        victim_is_individual=True,
        compensation_claimed_before=False,
    )
    worst.answer("how_money_left", MoneyLeft.CREDENTIALS_TRICKED)  # the longest sentence
    assert for_letters(worst) is not None
    return worst


STORY = ("He said he was from my bank and that my account would be blocked today. " * 12)[:800]


def test_the_longest_letters_with_the_longest_list_still_fit_the_outbox():
    entries = full_list("10000000.99")
    assert len(entries) >= 8  # 150 to 170 characters a line: the budget is full
    worst = worst_case(entries)
    draft, _ = save_bank_complaint(worst)  # each would raise if its body were too long
    assert "Other fraudulent transactions" in draft.body
    for kind in (OMBUDSMAN, DraftKind.REPLY_TO_BANK):
        draft, _ = save_letter(worst, kind, STORY)
        assert "averyveryverylongupiname.1234567890@okhdfcbank" in draft.body


def test_the_compensation_application_with_the_longest_list_fits_too():
    # It exists only for a loss of up to ₹50,000, so its amounts are smaller.
    worst = worst_case(full_list("4999.99"))
    draft, _ = save_letter(worst, DraftKind.COMPENSATION_APPLICATION, STORY)
    assert "averyveryverylongupiname.1234567890@okhdfcbank" in draft.body


def test_too_many_payments_for_a_letter_leave_the_blanks_and_say_so():
    many = [paid(f"p{i}", "100", reference=f"7{i:011d}") for i in range(1, MAX_LISTED + 2)]
    found = case(*many)
    assert for_letters(found) is None and too_many(found) == MAX_LISTED + 1
    assert letters_problems(found) == []  # nothing to fix: they just don't fit
    body = bank_complaint_of(found)[1]
    assert "Transaction reference (UTR): [UTR, from your bank statement or app]" in body
    shown = render_case_file(found)
    assert "There are 21 of these payments, more than a letter can list" in shown
    assert "The evidence pack lists them all: the victim makes it with /pack." in shown
    assert for_pack(found) is not None  # a pack has no such limit
    assert too_many(case(*many[:MAX_LISTED])) is None  # 20 fit
    assert for_letters(case(*many[:MAX_LISTED])) is not None
    assert too_many(case(paid("p1", "50000"))) is None  # a disagreement is not "too many"


def test_a_few_very_long_lines_can_be_too_many_too():
    assert fits_a_letter(ledger([long_line(f"p{i}") for i in range(1, 10)]))  # type: ignore[arg-type]
    found = ledger([long_line(f"p{i}") for i in range(1, 11)])
    assert found is not None and len(found.taken) < MAX_LISTED
    assert not fits_a_letter(found)


def test_the_victim_hears_when_there_are_too_many_payments_to_list(tmp_path):
    from test_evidence_flow import app, pasted

    from fraud_recovery.store import CaseStore

    messages = [
        f"Rs.100.00 debited from a/c **1234 on 26-12-26 to VPA fraud@ybl (UPI Ref No "
        f"6123456789{i:02d})."
        for i in range(MAX_LISTED + 1)
    ]
    store = CaseStore(tmp_path / "cases.db")
    try:
        answers = ["yes", "yes"] * len(messages)
        commands, victim, _ = app(store, tmp_path, *pasted(*messages), *answers)
        commands.sms("")
        assert "You have confirmed 21 payments, more than a letter can list" in victim.text
        assert "Type /pack for a PDF that lists them all" in victim.text
        commands.pack("")  # and the pack does
        assert "It has 21 payments and 21 messages from your bank." in victim.text
    finally:
        store.close()


# ------------------------------------------------------------------ found by mutation testing


def test_a_case_whose_only_confirmed_payment_is_unusable_says_so():
    found = case(paid("p1", amount=None))
    assert ledger(found.payments) is not None
    assert for_letters(found) is None
    assert letters_problems(found) == ["payment p1 has no amount or date, so it can't be listed"]


def test_too_many_payments_that_also_disagree_report_the_disagreement():
    many = case(*[paid(f"p{i}", "2000", reference=f"7{i:011d}") for i in range(1, 22)])
    assert too_many(many) is None  # ₹42,000 taken, more than the ₹40,000 lost: that comes first
    assert letters_problems(many)[0].startswith("the payments you confirmed as the fraud add up")


def test_a_story_cant_use_the_numbers_of_payments_the_letter_doesnt_list():
    misfit = case(paid("p1", "50000", at=time(22, 42)))
    story = (
        "A man called at 10:42 PM. ₹50,000 left my account by UPI, UTR 712345678901, that night."
    )
    problems = check_story(story, misfit)
    assert any("aren't in the case file" in problem for problem in problems)
    for number in ("50000", "712345678901"):
        assert any(number in problem for problem in problems)


def test_a_waiting_bank_complaint_is_current_only_with_the_payments_in_it():
    found = case(paid("p1"))
    draft, _ = save_bank_complaint(found)
    assert says_the_same(found, draft) and letter_is_current(found)
    found.payments = [paid("p1"), paid("p2", "100", reference="712345678909")]
    assert not says_the_same(found, draft) and not letter_is_current(found)
