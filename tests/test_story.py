"""The story check: the one part of a letter the model writes says only what the case file says."""

from datetime import date
from decimal import Decimal

import pytest

from fraud_recovery import claims
from fraud_recovery.case import Case
from fraud_recovery.deadlines import MoneyLeft
from fraud_recovery.story import MAX_CHARS, allowed_numbers, check_story

TODAY = date(2027, 1, 10)


def case(how: MoneyLeft | None = None, confirmed: bool = True, **known) -> Case:
    found = Case(today=TODAY)
    found.record({"transaction_date": date(2027, 1, 3), "gross_loss_inr": Decimal(40_000), **known})
    if how is not None:
        found.record({"how_money_left": how})
        if confirmed:
            found.answer("how_money_left", how)
    return found


def test_a_plain_story_passes():
    story = "A man called me, said he was from my bank, and asked me to update my KYC."
    assert check_story(story, case()) == []


@pytest.mark.parametrize(
    ("story", "problem"),
    [
        ("Too short.", "is too short (at least 20 characters)"),
        ("x" * (MAX_CHARS + 1), f"is too long ({MAX_CHARS + 1} characters; at most {MAX_CHARS})"),
        ("Dear Sir,\nA man called me about my KYC.", "is written as a letter"),
        ("He told me to call 98765 43210 for a refund.", "gives a phone number"),
        # Bold marks run "98765 43210" into "1930": seen only with the marks as spaces.
        ("He gave me **98765 43210****1930** to call back.", "gives a phone number"),
        ("He sent me a link to sbi-kyc-update.in to fill in.", "gives a link or website"),
        ("The OTP was 482913, and he asked me for it.", "contains what looks like a secret"),
    ],
)
def test_a_story_is_refused_with_the_reason(story, problem):
    assert any(found.startswith(problem) for found in check_story(story, case()))


def test_a_story_may_say_how_a_code_was_given():
    # "I read out the OTP" tells what the fraudster did; a reply saying it would ask for one.
    story = "He said my account would be blocked, and I read out the OTP that came to my phone."
    assert check_story(story, case(MoneyLeft.CREDENTIALS_TRICKED)) == []


def test_numbers_must_come_from_the_case_file():
    day = date(2027, 1, 4)
    known = case(recovered_inr=Decimal(5_000), reported_to_bank_on=day,
                 bank_complaint_number="HD123456", reported_to_ncrp_on=day)  # fmt: skip
    told = (
        "On 3 Jan 2027 they took ₹40,000; I got ₹5,000 back and reported it on 4 January "
        "(complaint HD123456). ₹35,000 is still lost; I called 1930 today, 10 Jan 2027."
    )
    assert check_story(told, known) == []
    [problem] = check_story("He called me at 10:30 and took 2 payments of ₹20,000.", known)
    assert problem.startswith("has numbers that aren't in the case file (2, 30, 20000)")
    # A [blank] is for the victim to fill in, so its words don't count.
    assert check_story("He called me at [time of the call] from an unknown number.", known) == []
    assert check_story("He called me at [the time, such as 10:30] about my KYC.", known) == []


def test_the_numbers_allowed_are_the_letter_facts_and_today():
    known = case(MoneyLeft.TAKEN_WITHOUT_VICTIM, confirmed=False, recovered_inr=Decimal(5_000))
    assert allowed_numbers(known) == {1930, 3, 2027, 10, 40000, 5000, 35000}


# Claims about who paid, or about a code, against what the victim confirmed.
PAID = "I transferred the money myself to his account."
DID_NOT_PAY = "I did not make this payment at all."
GAVE = "I told him the OTP because he said it was for KYC."
NO_CODE = "I never shared any OTP or PIN with anyone."
ALLOWED = {
    MoneyLeft.TAKEN_WITHOUT_VICTIM: {DID_NOT_PAY, NO_CODE},
    MoneyLeft.CREDENTIALS_TRICKED: {DID_NOT_PAY, GAVE},
    MoneyLeft.PAID_UNDER_THREAT: {PAID},
    MoneyLeft.PAID_AFTER_DECEPTION: {PAID},
}


@pytest.mark.parametrize("how", list(MoneyLeft))
@pytest.mark.parametrize("story", [PAID, DID_NOT_PAY, GAVE, NO_CODE])
def test_claims_about_the_payment_must_match_the_confirmed_answer(how, story):
    problems = check_story(story, case(how))
    if story in ALLOWED[how]:
        assert problems == []
    else:
        [problem] = problems
        assert problem.endswith(f"the victim confirmed how_money_left: {how}")


@pytest.mark.parametrize("story", [PAID, DID_NOT_PAY, GAVE, NO_CODE])
def test_an_unconfirmed_reading_allows_no_claim_about_the_payment(story):
    for known in (case(), case(MoneyLeft.PAID_UNDER_THREAT, confirmed=False)):
        [problem] = check_story(story, known)
        assert problem.endswith(
            "the victim hasn't confirmed how the money left: leave it out (the letter says it "
            "once they confirm it in the app)"
        )


def test_a_report_needs_its_saved_date():
    story = "I have already reported this to the bank and to the cyber cell."
    assert check_story(story, case()) == [
        "says it was reported to 1930, and the case file has no reported_to_ncrp_on",
        "says it was reported to the bank, and the case file has no reported_to_bank_on",
    ]
    reported = case(reported_to_bank_on=date(2027, 1, 3), reported_to_ncrp_on=date(2027, 1, 3))
    assert check_story(story, reported) == []
    assert check_story("I will report it to the bank and the cyber cell soon.", case()) == []


def test_a_police_complaint_is_refused():
    for story in ("I filed an FIR at the local police station.", "I lodged a police complaint."):
        [problem] = check_story(story, case())
        assert problem.startswith("says a police complaint was made")
    assert check_story("I have not gone to the police yet, as I was scared.", case()) == []
    assert check_story("I have not filed a police complaint yet, as I was scared.", case()) == []


def test_the_shared_claims_read_hinglish_too():
    assert claims.says_gave_a_code("Maine usko OTP bata diya")
    assert claims.says_reported("maine bank ko bata diya tha") == {"bank"}
    assert claims.numbers("₹1.2 lakh and 50k") == {120000, 50000}
