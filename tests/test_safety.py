"""Safety gates: secrets masked on the way in; unlisted contacts and requests for secrets refused
on the way out; the same checks on drafts; numbers found nowhere else logged."""

import asyncio
import json
import time
from datetime import date
from decimal import Decimal

import pytest

from fraud_recovery.agent import Agent, AgentConfig, TurnResult
from fraud_recovery.case import Case
from fraud_recovery.llm import AssistantMessage, FakeLLM, ToolCall, UserMessage
from fraud_recovery.safety import (
    INPUT_NOTICE,
    SECRET_MARK,
    check_draft,
    check_reply,
    luhn_ok,
    mask_secrets,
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
        ("Visit rbi-refund.in to claim.", "website that isn't an official contact (rbi-refund.in)"),
        ("Go to cybercrime.gov.in.example.com", "(cybercrime.gov.in.example.com)"),
        ("See https://bit.ly/abc", "(https://bit.ly/abc)"),
        ("Visit rbi.org.in for more.", "(rbi.org.in)"),
        ("Email help@sbi-care.com.", "email address that isn't an official contact"),
        ("Please share your OTP so I can check.", "asks for an OTP"),
        ("What is your PIN?", "asks for an OTP"),
        ("Send me the card number to block it.", "asks for an OTP"),
        ("Give me your card details.", "asks for an OTP"),
    ],
)
def test_unlisted_contacts_and_requests_for_secrets_are_refused(reply, problem):
    problems = check_reply(reply)
    assert any(problem in p for p in problems), problems


def test_the_gates_take_linear_time():
    # A 20,000-character paste once took seconds: a pattern re-scanned long runs from every
    # position. Every check together must stay well under a second (about 0.13 s at most when
    # measured). The best of three runs is timed, so a busy machine can't fail the test, while
    # a quadratic pattern (about 4 s every time) still would.
    def seconds(text: str) -> float:
        start = time.perf_counter()
        mask_secrets(text)
        check_reply(text)
        check_draft(text, text)
        ungrounded_numbers(text, text)
        return time.perf_counter() - start

    for text in ("a" * 20_000, "a." * 10_000, "1" * 20_000, "1-" * 10_000, "a@" * 10_000):
        assert min(seconds(text) for _ in range(3)) < 1.0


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


def test_propose_action_refuses_a_draft_with_an_unlisted_number():
    case = Case(
        today=TODAY,
        known={"transaction_date": date(2027, 1, 3), "gross_loss_inr": Decimal(40_000)},
    )
    result = default_registry().execute(
        ToolCall(
            id="c1",
            name="propose_action",
            arguments={
                "kind": "reply_to_bank",
                "subject": "Refund",
                "body": "Please call me on 98765 43210 about the refund of ₹40,000.",
            },
        ),
        case,
    )
    assert result.is_error
    assert result.content.startswith("Nothing was drafted: the draft gives a phone number")
    assert case.outbox == []
