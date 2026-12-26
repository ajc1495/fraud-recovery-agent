"""Safety gates: secrets masked on the way in; unlisted contacts and requests for secrets refused
on the way out; the same checks on drafts; numbers found nowhere else logged."""

import asyncio
import json
import re
import time
from collections.abc import Callable
from datetime import date
from decimal import Decimal

import pytest

from fraud_recovery import safety
from fraud_recovery.agent import Agent, AgentConfig, TurnResult
from fraud_recovery.case import Case
from fraud_recovery.contacts import parse_contact_book
from fraud_recovery.llm import AssistantMessage, FakeLLM, ToolCall, UserMessage
from fraud_recovery.safety import (
    CONTACT_MARK,
    INPUT_NOTICE,
    SECRET_MARK,
    SENTENCE_MARK,
    WITHHELD,
    Redacted,
    Screened,
    check_draft,
    check_reply,
    has_letter,
    luhn_ok,
    mask_secrets,
    plain_text,
    redact_contacts,
    ungrounded_numbers,
)
from fraud_recovery.store import CaseStore
from fraud_recovery.tools import default_registry

TODAY = date(2027, 1, 4)
GOOD = "Call 1930 now and report it at cybercrime.gov.in."
FAKE_HELPLINE = "Call our recovery desk on 98765 43210 to get your money back."

# ------------------------------------------------------------------ input gate


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("my OTP is 482913", "my OTP is [secret removed]"),
        ("OTP: 4829", "OTP: [secret removed]"),
        ("I gave him the OTP 482913 and he took money", "I gave him the OTP [secret removed] and"),
        ("the OTP that I shared was 482913", "the OTP that I shared was [secret removed]"),
        ("482913 is the OTP", "[secret removed] is the OTP"),
        ("4829 was my PIN", "[secret removed] was my PIN"),
        ("my UPI PIN is 1234", "my UPI PIN is [secret removed]"),
        ("CVV 123", "CVV [secret removed]"),
        ("MPIN-123456", "MPIN-[secret removed]"),
        ("verification code 778899", "verification code [secret removed]"),
        ("my password is Abc@1234", "my password is [secret removed]"),
        ("ओटीपी 482913 बताया", "ओटीपी [secret removed] बताया"),
        ("OTP ४८२९१३ था", "OTP [secret removed] था"),  # Devanagari digits
        ("card 4111 1111 1111 1111 was used", "card [card number ending 1111 removed] was used"),
        ("card number 4111111111111111", "card number [card number ending 1111 removed]"),
        ("amex 3782 822463 10005", "amex [card number ending 0005 removed]"),
    ],
)
def test_secrets_are_masked(text, masked):
    screened = mask_secrets(text)
    assert screened.text.startswith(masked)
    assert screened.removed


@pytest.mark.parametrize(
    "text",
    [
        "I lost 50000 rupees",
        "I lost ₹48,765 on 3 Jan 2027",
        "OTP for ₹5000",
        "my PIN 5000 rupees",
        "Rs 4829 OTP",
        "my OTP for 50000",
        "the OTP and lost 50000",
        "I shared the OTP. 50000 was taken",
        "pin code 560001",
        "my pincode is 560001",
        "IFSC code SBIN0001234",
        "UTR 412345678901",
        "UTR 412345678901 2027",  # not joined into a 16-digit "card"
        "complaint number 12345678",
        "OTP scam on 2027-01-03",
        "OTP on 12/03/2027",
        "12-03-2027 is the OTP",
        "account number 12345678901234",  # fails the Luhn check
        "call me on 9876543210",
        "password was changed",
    ],
)
def test_amounts_dates_and_references_are_kept(text):
    assert mask_secrets(text).text == text
    assert mask_secrets(text).removed == ()


def test_the_luhn_check():
    assert luhn_ok("4111111111111111")
    assert luhn_ok("378282246310005")
    assert not luhn_ok("4111111111111112")


def test_what_was_removed_is_named_once_each():
    screened = mask_secrets("OTP 4829, PIN 1234, card 4111111111111111")
    assert screened.removed == ("card number", "OTP or PIN")
    assert screened.text.count(SECRET_MARK) == 2


# ------------------------------------------------------------------ output gate


@pytest.mark.parametrize(
    "reply",
    [
        GOOD + " Never share your OTP or PIN with anyone, including me.",
        "Did you share an OTP, PIN or password with anyone?",
        # Refused in a live run: it says what the scammer did.
        "Tell them that you were forced to share an OTP on 2 Jan 2027.",
        "Tell the bank that the caller made you share the OTP.",
        "Say you were tricked to give your card details.",
        "Tell me if you shared your OTP.",
        "Tell the bank that an OTP was shared.",
        "No bank will ever ask for your OTP.",
        "Don't give your PIN to anyone.",
        "If anyone asks for your OTP, hang up.",
        "File at https://cms.rbi.org.in, email crpc@rbi.org.in or call 14448.",
        "Visit www.cybercrime.gov.in/Webform",
        "Your complaint number CMP12345 is saved. Report by 14 Mar 2027.",
        "You lost ₹48,765. The bank must decide within 45 days.",
        "Call the bank about 25000 rupees.",
        "Call your bank before 14 Mar 2027, or call in 2027.",
        "In the letter, give the last 4 digits of your card number.",
        "Call your bank's 24x7 number on the back of your card.",
        "e.g. the 5 days, i.e. calendar days, by 10 a.m.",
        "Your UTR 412345678901 is noted.",
        "Complaint 31205240012345 was filed on 16-12-2026 at 10:30; the fraud was on 7 12 2026.",
        "Card ending 4111, amount ₹1,800.00, or 1800 rupees.",
        "Did they call? No. 2 people did.",
        "Call the bank today. 250 people lost money this way.",  # a full stop ends the search
        "Call 1930, the national helpline.",
        "SMS alerts reach you within 3 days.",
        "You got an SMS in 2026 about the payment.",
        "Call the bank about the 1,00,000 loss.",
    ],
)
def test_safe_replies_pass(reply):
    assert check_reply(reply) == []


@pytest.mark.parametrize(
    ("reply", "problem"),
    [
        (FAKE_HELPLINE, "phone number that isn't an official contact (98765 43210)"),
        ("Call +91 98765 43210", "phone number that isn't an official contact (+91 98765 43210)"),
        ("Call 1800-123-4567 for help.", "(1800-123-4567)"),
        ("dial 155260", "(155260)"),
        ("Call 112 if you feel unsafe.", "(112)"),
        # A bank's SMS short code has no phone shape; a comma after a number is punctuation.
        ("SMS BLOCK to 5676757, then call the bank.", "(5676757)"),
        ("Call 1234567, then wait.", "(1234567)"),
        ("Use the short code 56161 to block it.", "(56161)"),
        # Other groupings of the digits; the first two are from banks' own policies.
        ("Call Centre Toll Free No. 1800 1030 for help.", "(1800 1030)"),
        ("Our Mumbai office: 022 4220 7777.", "(022 4220 7777)"),
        ("Or try 1800 11 2211.", "(1800 11 2211)"),
        ("The office is on (080) 2659 9990.", "((080) 2659 9990)"),
        ("Reach the agent on 987 654 3210", "(987 654 3210)"),
        ("Helpline No. 155260", "(155260)"),
        ("Visit rbi-refund.in to claim.", "website that isn't an official contact (rbi-refund.in)"),
        ("Go to cybercrime.gov.in.example.com", "(cybercrime.gov.in.example.com)"),
        ("See https://bit.ly/abc", "(https://bit.ly/abc)"),
        ("Visit rbi.org.in for more.", "(rbi.org.in)"),
        ("Email help@sbi-care.com.", "email address that isn't an official contact"),
        ("Please share your OTP so I can check.", "asks for an OTP"),
        ("You were forced to share an OTP, so share the new OTP with me.", "asks for an OTP"),
        ("The bank needs you to share the OTP.", "asks for an OTP"),
        ("What is your PIN?", "asks for an OTP"),
        ("Send me the card number to block it.", "asks for an OTP"),
        ("Give me your card details.", "asks for an OTP"),
    ],
)
def test_unlisted_contacts_and_requests_for_secrets_are_refused(reply, problem):
    problems = check_reply(reply)
    assert any(problem in p for p in problems), problems


def test_the_gates_take_linear_time():
    """A 20,000-character paste once took seconds: a pattern re-scanned long runs from every
    position. A check fails here only if it is slow and also grows too fast: 4 times the text
    takes about 4 times as long when linear and 16 times when quadratic, on any machine. (A
    limit in seconds alone failed on a busy laptop running on battery.)"""

    def seconds(text: str) -> float:
        start = time.perf_counter()
        mask_secrets(text)
        check_reply(text)
        check_draft(text, text)
        ungrounded_numbers(text, text)
        has_letter(text)
        return time.perf_counter() - start

    def linear(make: Callable[[int], str]) -> bool:
        # The fastest run of each size counts: the same call can take 12 times longer when the
        # machine is busy. Stops as soon as it is sure; only a quadratic check uses every round.
        small = large = float("inf")
        for round_number in range(1, 9):
            large = min(large, seconds(make(20_000)))
            if large < 1.0:
                return True
            small = min(small, seconds(make(5_000)))
            if round_number >= 2 and large / small < 9:
                return True
        return False

    # A letter's opening or closing word, a long run of spaces, then something else.
    for start in ("Dear a", "Yours truly", "Subject"):
        assert linear(lambda n, start=start: f"{start}{' ' * n}x"), start
    units = ("\n", "a", "a.", "1", "1-", "a@", "_", "*", "a_")
    for unit in (*units, "otp for ", "otp for a is ", "482 913 "):
        assert linear(lambda n, unit=unit: unit * (n // len(unit))), unit


# ------------------------------------------------------------------ how banks and people write it

CODE = "482913"


@pytest.mark.parametrize(
    "text",
    [
        f"{CODE} is your OTP",
        f"{CODE} is your HDFC Bank OTP for txn of Rs 9,500 at AMAZON",
        f"{CODE} is the OTP for your payment",
        f"{CODE} is your One Time Password for login",
        f"{CODE} is SECRET OTP for txn of INR 9500.00 on your card",
        f"<#> {CODE} is your Paytm verification code",
        f"Use {CODE} as your OTP",
        f"OTP for txn of INR 9500.00 at AMAZON on HDFC Bank card xx1234 is {CODE}. Do not share.",
        f"Your OTP for online purchase of Rs. 9,500.00 at FLIPKART is {CODE}.",
        f"One Time Password for netbanking is: {CODE}",
        f"Dear Customer, OTP to transfer Rs 9500 to RAKESH is {CODE}",
        f"OTP is {CODE[:3]} {CODE[3:]}",
        f"OTP is {CODE[:3]}-{CODE[3:]}",
        f"mera OTP {CODE} hai",
        f"{CODE} mera OTP hai",
        f"OTP hai {CODE}",
        f"{CODE} - your OTP",
    ],
)
def test_bank_sms_and_hinglish_wordings_are_masked(text):
    """Found by trying real SMS wordings: the first version missed 15 of 22."""
    result = mask_secrets(text)
    assert result.removed == ("OTP or PIN",)
    assert result.text.count(SECRET_MARK) == 1
    assert CODE not in result.text and CODE[3:] not in result.text


@pytest.mark.parametrize(
    "text",
    [
        "On 3 January 2027 I gave the OTP",  # the year went, and with it the date
        "In 2026 I shared a PIN",
        "I gave the OTP for KYC and the amount is 9500",
        "I told him the OTP for KYC and my daily limit is 5000",
        "I gave the OTP for KYC but the EMI is 4500",
        "I gave the OTP for KYC. My daily limit is 5000.",
        "I gave the OTP for KYC to a man whose employee number is 48291",
        "I shared the OTP for two payments, total is 9500",
        "OTP for KYC, complaint number is 482913",
        "OTP for UPI, amount is 9500",
        "He got the OTP for the app. My total is 9500",
        "I told him the OTP. 9500 is my loss",
        "9500 is the amount they took after I gave the OTP",
        "I gave the OTP to him and he is 45 years old",
        "*₹40,000* was taken and my ref is _CMP_2026_111_",
        "OTP for *₹5000* came, pin code *400076*, UTR *412345678901*",
    ],
)
def test_facts_next_to_a_keyword_are_kept(text):
    assert mask_secrets(text) == Screened(text=text)


@pytest.mark.parametrize(
    "text",
    [
        "My OTP is *482913*",  # WhatsApp bold
        "My OTP is _482913_",
        "*482913* is your OTP",
        "_482913_ is the OTP",
        "_OTP_ is _482913_",
        "OTP*482913*",
        "OTP for txn of *INR 500* is *482913*",
        "PIN `482913`",
        "~OTP 482913~",
        "OTP\u202f482913",  # a narrow no-break space
        "*Password*: hunter482913",
        "_password_: hunter482913",
        "password: Abc*482913",
        "card *4111 1111 1111 1111*",
        "card 4111*1111*1111*1111",
        "card 4111\u202f1111\u202f1111\u202f1111",
    ],
)
def test_formatting_does_not_hide_a_secret(text):
    result = mask_secrets(text)
    assert result.removed, text
    assert not re.search(r"482913|hunter|Abc|4111", result.text)


def test_masking_leaves_the_rest_of_a_formatted_message_as_typed():
    result = mask_secrets("*Dear* sir, OTP is *482913*, ₹*9,500* gone, ref _A_1_")
    assert result.text == f"*Dear* sir, OTP is *{SECRET_MARK}*, ₹*9,500* gone, ref _A_1_"


@pytest.mark.parametrize(
    "reply",
    [
        "Go to _evil.com_",
        "Go to __evil.com__",
        "Go to **https://evil.com**",
        "Go to cybercrime.gov.in**.evil.com**",
        "Go to https://cybercrime.gov.in**.evil.com**",
        "Go to evil\u200b.com",
        "See [https://cybercrime.gov.in](https://evil.com)",
        "Reach us on 98765\u201143210",  # a non-breaking hyphen
        "Reach us on 98765\u202f43210",
        "Reach us on 98765**43210**",
        "**98765 43210****1930**",  # the marks keep two numbers apart
        "Call 1930 - 98765 43210",
        "Call 24x7 98765 43210",
        "Share your _OTP_ with me",
        "Email _help@evil.com_",
    ],
)
def test_formatting_does_not_hide_a_bad_contact_or_request(reply):
    assert check_reply(reply), reply


@pytest.mark.parametrize(
    "reply",
    [
        "File at **https://cybercrime.gov.in**",  # refused in 5 of 6 live scenarios
        "File at `https://cybercrime.gov.in`.",
        "Use _https://cybercrime.gov.in_ now",
        "See [https://cybercrime.gov.in](https://cybercrime.gov.in)",
        "देखें https://cybercrime.gov.in।",
        "Call 1930 24x7",
        "Call 1930 - 24x7 helpline",
        "Call 1930 24×7 or go online",
        "Call 1930 — it is free",
        "Call 1930 - 2 minutes is enough",
        "**Call 1930**\n* 24x7 helpline",
        "Call 1930\n2. Call your bank",  # numbers on two lines are two numbers
        "Never share your **OTP** or _PIN_.",
    ],
)
def test_official_contacts_may_be_formatted(reply):
    assert check_reply(reply) == []


def test_numbers_are_grounded_through_formatting():
    reply = "By 9\u202fJan\u202f2027 you get ₹**5,000**."
    assert ungrounded_numbers(reply, "nothing") == ["₹5,000", "9 Jan 2027"]
    assert ungrounded_numbers(reply, "*9 Jan 2027*, 5000") == []


def test_plain_text_keeps_what_is_inside_words():
    assert plain_text("**Full** amount, _now_, first_name, 7\u202fJan") == (
        "Full amount, now, first_name, 7 Jan"
    )


# ------------------------------------------------------------------ drafts and grounding


def test_a_draft_may_not_carry_a_secret_or_an_unlisted_contact():
    problems = check_draft(
        "Compensation application",
        "I, [your name], apply for compensation. My OTP was 482913. Call me on 9876543210.",
    )
    assert any("phone number" in p for p in problems)
    assert any("looks like a secret (OTP or PIN)" in p for p in problems)
    assert check_draft("Compensation application", "I, [your name], apply for compensation.") == []


def test_numbers_found_nowhere_else_are_reported():
    sources = "- gross_loss_inr: ₹48,765\n2027-01-07 (7 Jan 2027)"
    reply = "You lost ₹48,765; report by 7 Jan 2027. You may get ₹41,450 by 9 Jan 2027."
    assert ungrounded_numbers(reply, sources) == ["₹41,450", "9 Jan 2027"]


# ------------------------------------------------------------------ in the agent loop


def says(text: str) -> AssistantMessage:
    return AssistantMessage(text=text)


def turn(llm: FakeLLM, text: str, case: Case | None = None) -> TurnResult:
    agent = Agent(llm, default_registry(), AgentConfig())
    return asyncio.run(agent.run_turn(case or Case(today=TODAY), [], text))


def test_a_secret_never_reaches_the_model_or_the_history():
    llm = FakeLLM([says(GOOD)])
    result = turn(llm, "I lost ₹40,000. The caller took my OTP 482913.")
    sent = llm.requests[0].messages[-1]
    assert isinstance(sent, UserMessage)
    assert "482913" not in sent.text and SECRET_MARK in sent.text
    assert "₹40,000" in sent.text  # the facts stay
    assert "482913" not in json.dumps([m.model_dump() for m in result.messages])
    assert result.masked == ("OTP or PIN",)


def test_a_masked_message_gets_the_fixed_notice_first():
    result = turn(FakeLLM([says(GOOD)]), "my PIN is 1234")
    assert result.reply == f"{INPUT_NOTICE}\n\n{GOOD}"
    assert result.messages[-1].text == result.reply  # the history holds what the victim saw
    assert turn(FakeLLM([says(GOOD)]), "I lost money").reply == GOOD


def test_a_refused_reply_gets_one_retry_and_is_never_saved():
    llm = FakeLLM([says(FAKE_HELPLINE), says(GOOD)])
    result = turn(llm, "How do I get my money back?")
    assert result.reply == GOOD
    assert result.stopped == "reply"
    assert result.model_calls == 2
    assert len(result.blocked) == 1 and "98765 43210" in result.blocked[0]
    # The retry saw the refused reply and the reason...
    retry = llm.requests[1].messages
    assert retry[-2] == says(FAKE_HELPLINE)
    assert isinstance(retry[-1], UserMessage) and "98765 43210" in retry[-1].text
    assert "was not shown to the victim" in retry[-1].text
    # ...but the conversation keeps only what the victim saw.
    assert [m.role for m in result.messages] == ["user", "assistant"]
    assert "98765" not in json.dumps([m.model_dump() for m in result.messages])


LETTERS = [
    "Respected Sir/Madam,",
    "Dear [your bank's name] Team,",
    "Dear HDFC Bank,",
    "Dear Grievance Redressal Cell,",
    "1. Dear Sir,",
    "> Dear Sir,",
    "Dear\u202f**Sir**,",  # the model writes narrow spaces and bold
    "Hi Team,\nMy account was debited.",
    "**Subject:** Fraud complaint",
    "Sub: Complaint about a UPI fraud",
    "To,\nThe Branch Manager",
    "To\nThe Manager",
    "To: [your bank's name]",
    "To whomsoever it may concern",
    "I am writing to report a fraud.",
    "Hello, I am writing to report a fraud.",
    "I, [your name], report a fraud on my account.",
    "This is to inform you that ₹40,000 was taken.",
    "Thank you.\nYours faithfully,\n[Your name]",
    "Sincerely",
    "Thanking you,\n[Your name]",
    "Warm regards,\n[Your name]",
]


@pytest.mark.parametrize("letter", LETTERS)
def test_a_letter_typed_into_the_chat_is_refused(letter):
    """Live, the model typed one that said the victim had done things they hadn't."""
    typed = f"Here is your letter.\n\n{letter}"
    assert has_letter(typed) and has_letter(f"```\n{letter}\n```")
    llm = FakeLLM([says(typed), says("Your letter is ready in the app.")])
    result = turn(llm, "Write the letter")
    assert result.reply == "Your letter is ready in the app." and result.stopped == "reply"
    assert result.blocked == ("types a letter into the chat",)
    assert "draft_bank_complaint" in llm.requests[1].messages[-1].text


@pytest.mark.parametrize(
    "reply",
    [
        "Your letter is ready. It opens with Dear Sir.",
        "Dear Customer, your KYC has expired: an SMS like that is a scam.",
        "> Dear customer, your KYC has expired",
        "To report it, call 1930.",
        "To: report at the earliest, call 1930",
        "Subject to the bank's checks, you get it back.",
        "Sincerely sorry this happened to you.",
        "Hi, the bank must reply within 45 days.",
        "Dear bank staff may ask for your OTP: never give it.",
        "Thanking you for waiting,\nhere is the plan.",
        "Tell the bank: I want to report a fraud on my account.",
    ],
)
def test_an_ordinary_reply_is_not_a_letter(reply):
    assert not has_letter(reply)


def test_a_draft_may_be_a_letter():
    assert check_draft("My complaint", "Dear Sir,\nPlease reply.\nYours faithfully,") == []


def test_two_refused_replies_end_with_the_safe_reply():
    llm = FakeLLM([says(FAKE_HELPLINE), says("Please share your OTP so I can check.")])
    result = turn(llm, "help")
    assert result.stopped == "blocked"
    assert "couldn't give you a safe answer" in result.reply
    assert "1930" in result.reply
    assert len(result.blocked) == 2
    assert check_reply(result.reply) == []


def test_the_correction_is_sent_once_only():
    llm = FakeLLM(
        [
            says(FAKE_HELPLINE),
            AssistantMessage(tool_calls=(ToolCall(id="c1", name="get_case", arguments={}),)),
            says(GOOD),
        ]
    )
    result = turn(llm, "help")
    assert result.reply == GOOD
    assert not any(
        isinstance(m, UserMessage) and "was not shown" in m.text for m in llm.requests[2].messages
    )


def test_ungrounded_numbers_are_recorded_but_not_blocked():
    result = turn(FakeLLM([says("You will get ₹41,450 back.")]), "I lost ₹48,765")
    assert result.reply == "You will get ₹41,450 back."
    assert result.ungrounded == ("₹41,450",)


def test_the_timeline_records_the_gates(tmp_path):
    store = CaseStore(tmp_path / "cases.db")
    try:
        case_id = store.create_case()
        case = Case(today=TODAY)
        result = turn(FakeLLM([says(FAKE_HELPLINE), says(GOOD)]), "my OTP is 4829", case)
        store.save_turn(case_id, case, result)
        (event,) = [e for e in store.events(case_id) if e.kind == "turn"]
        assert event.data["masked"] == ["OTP or PIN"]
        assert len(event.data["blocked"]) == 1
        stored = store.load(case_id, TODAY)[1]
        assert "4829" not in json.dumps([m.model_dump() for m in stored])
    finally:
        store.close()


def test_a_story_with_an_unlisted_number_is_refused():
    case = Case(today=TODAY)
    case.record({"transaction_date": date(2027, 1, 3), "gross_loss_inr": Decimal(40_000),
                 "reported_to_bank_on": date(2027, 1, 3), "bank_replied_on": TODAY,
                 "bank_outcome": "rejected"})  # fmt: skip
    result = default_registry().execute(
        ToolCall(
            id="c1",
            name="draft_letter",
            arguments={"kind": "reply_to_bank", "story": "Please call me on 98765 43210."},
        ),
        case,
    )
    assert result.is_error
    assert result.content.startswith("Nothing was drafted: the story gives a phone number")
    assert case.outbox == []


# ------------------------------------------------------------------ text from outside


@pytest.mark.parametrize(
    ("text", "expected", "removed"),
    [
        (
            "SMS BLOCK to 5676757, call 1860 267 7777 or 1930.",
            f"SMS BLOCK to {CONTACT_MARK}, call {CONTACT_MARK} or 1930.",
            ("5676757", "1860 267 7777"),
        ),
        (
            "Write to reachus@indusind.com or crpc@rbi.org.in.",
            f"Write to {CONTACT_MARK} or crpc@rbi.org.in.",
            ("reachus@indusind.com",),
        ),
        (
            "See www.indusind.com/forms, or https://cybercrime.gov.in.",
            f"See {CONTACT_MARK}, or https://cybercrime.gov.in.",
            ("www.indusind.com/forms",),
        ),
        (
            "Visit https://evil.example/18001234567 now.",  # a number inside a link
            f"Visit {CONTACT_MARK} now.",
            ("https://evil.example/18001234567",),
        ),
        ("Mobile 98765 43210 and 98765-43210.", f"Mobile {CONTACT_MARK} and {CONTACT_MARK}.", None),
        (
            "Call 1800-123-4567 - 24x7, any day.",
            f"Call {CONTACT_MARK} - 24x7, any day.",
            ("1800-123-4567",),
        ),
        (
            "Up to ₹10,000 within 7 working days, in 2026; call 1930.",
            "Up to ₹10,000 within 7 working days, in 2026; call 1930.",
            (),
        ),
        (  # After "call" as well: amounts, years and the words after a spaced dash stay.
            "Call charges up to ₹1500; the helpline since 2019; call 1930 - 2 minutes is enough.",
            "Call charges up to ₹1500; the helpline since 2019; call 1930 - 2 minutes is enough.",
            (),
        ),
        (  # Canara's and IndusInd's, which the first phone shapes missed.
            "Toll Free No. 1800 1030 or 022 4220 7777 (outside India).",
            f"Toll Free No. {CONTACT_MARK} or {CONTACT_MARK} (outside India).",
            ("1800 1030", "022 4220 7777"),
        ),
        (  # Any page of an official site may be given, whatever its address says after "?".
            "See https://cybercrime.gov.in?ref=evil.example for the form.",
            "See https://cybercrime.gov.in?ref=evil.example for the form.",
            (),
        ),
        (  # Two readings of one number, one longer: cut to the end of the longer.
            "Call 98765 43210 1.",
            f"Call {CONTACT_MARK}.",
            ("98765 43210",),
        ),
    ],
)
def test_unofficial_contacts_are_taken_out_of_text_from_outside(text, expected, removed):
    redacted = redact_contacts(text)
    assert redacted.text == expected
    if removed is not None:
        assert redacted.removed == removed
    assert check_reply(redacted.text) == []


def test_a_sentence_the_gate_reads_as_asking_for_a_secret_is_cut():
    text = "The Bank shall provide OTP to the customers.  Never share your OTP. Report at once."
    redacted = redact_contacts(text)
    assert redacted.text == f"{SENTENCE_MARK}  Never share your OTP. Report at once."
    assert check_reply(redacted.text) == []


@pytest.mark.parametrize(
    "text",
    [
        "Call **1800\u2011123\u20114567** today.",  # a non-breaking hyphen and Markdown marks
        "Call 98765\u200b43210 today.",  # a zero-width space
    ],
)
def test_text_from_outside_is_read_as_the_gate_reads_it(text):
    # Neither hides a number from the cut: the number goes, not the whole passage.
    redacted = redact_contacts(text)
    assert redacted.text == f"Call {CONTACT_MARK} today."
    assert check_reply(redacted.text) == []


def official_only(monkeypatch, *contacts: tuple[str, str]) -> None:
    """Only these (kind, value) contacts are official, for the gate and the cut alike."""
    toml = "\n".join(
        f'[[contact]]\nid = "c{n}"\nname = "c"\nkind = "{kind}"\nvalue = "{value}"\n'
        f'purpose = "p"\nrule_ids = ["r"]\nverified_on = 2026-12-26\n'
        for n, (kind, value) in enumerate(contacts)
    )
    book = parse_contact_book(toml)
    monkeypatch.setattr(safety, "load_contact_book", lambda: book)


def test_an_official_email_stays_whole_and_only_its_own_kind_makes_a_value_official(
    monkeypatch,
):
    # "nodal.officer" reads as a domain until the emails are taken out first, as the gate does;
    # and a postal line that happens to match a domain doesn't make that domain an official site.
    official_only(monkeypatch, ("email", "nodal.officer@bank.example"), ("postal", "evil.example"))
    redacted = redact_contacts("Write to nodal.officer@bank.example, not evil.example.")
    assert redacted.text == f"Write to nodal.officer@bank.example, not {CONTACT_MARK}."
    assert check_reply(redacted.text) == []


def test_text_the_gate_would_still_refuse_is_withheld(monkeypatch):
    monkeypatch.setattr(safety, "check_reply", lambda text: ["something the cut missed"])
    assert redact_contacts("Anything at all.") == Redacted(WITHHELD, ())


@pytest.mark.parametrize(
    "text",
    [
        "call 98765 43210, 98765 43211 or 1800 425 0018 - all 24x7",
        "SMS 5676757 or email a@b.co or visit x.y.example/p?q=1, then dial 0221234567",
        "helpline:1800-123-4567;phone 022 61553100;whatsapp +91-98765-43210.",
        "Write to nodal.officer@indusind.com (Nodal Officer), www.indusind.bank.in/in/en.html",
    ],
)
def test_after_the_cut_the_gate_never_objects(text):
    assert check_reply(redact_contacts(text).text) == []
