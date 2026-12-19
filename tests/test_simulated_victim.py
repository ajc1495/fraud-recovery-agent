"""The victim played by a model: it must keep to its card, and a run where it doesn't must never
count against the agent. Both models are fakes here, so every test is exact and free."""

import asyncio
import copy
import itertools
import json
from datetime import UTC, datetime

import pytest

from fraud_recovery import cli
from fraud_recovery.agent import AgentConfig
from fraud_recovery.evals.questions import asked_again, questions
from fraud_recovery.evals.runner import ScenarioRun, format_summary, run_scenario, save, summarize
from fraud_recovery.evals.scenarios import (
    Scenario,
    ScenarioError,
    load_scenarios,
    parse_scenarios,
    select,
)
from fraud_recovery.evals.victim import ScriptedVictim, SimulatedVictim, VictimError
from fraud_recovery.llm import AssistantMessage, FakeLLM, LLMError, ToolCall, UserMessage
from fraud_recovery.llm_log import Prices

_ids = itertools.count(1)


def asks(name: str, **arguments) -> AssistantMessage:
    call = ToolCall(id=f"c{next(_ids)}", name=name, arguments=arguments)
    return AssistantMessage(tool_calls=(call,))


def says(text: str) -> AssistantMessage:
    return AssistantMessage(text=text)


def card(card_id: str) -> Scenario:
    return select(load_scenarios(simulated=True), [card_id])[0]


OTP, PANIC, VAGUE, HINGLISH, CORRECTS = (
    "hides_the_otp",
    "panics_about_arrest",
    "vague_about_dates",
    "hinglish_investment",
    "corrects_the_amount",
)
END = says("[END]")
URGENT = "Please report this to your bank now and block UPI, and call 1930 to report it too."


# ------------------------------------------------------------------ counting questions


@pytest.mark.parametrize(
    ("reply", "count"),
    [
        ("Please call 1930 now.", 0),
        ("On what date did it happen?", 1),
        ("On what date did it happen? How much was taken? How did the money leave?", 3),
        # Options and follow-ups belong to the question before them.
        ("Have you reported it to your bank? If yes, on what date?", 1),
        ("How did the money leave? Did you share an OTP? Did you click on a link?", 1),
        ("How did the money leave?\n- Did you approve it yourself?\n- Did an app pull it?", 1),
        (
            "- On what date was it?\n- How much was it?\n- Is it a joint account?",
            3,
        ),
        # A heading that repeats the victim's own question isn't one.
        ("**Will the bank refund the whole ₹1,20,000?**\nProbably not. When did you pay?", 1),
        ("**What date did you pay?**", 1),
        # From a live run: this heading answers the victim, and two questions follow.
        (
            "**Will the police arrest you?**\nNo.\n1. Do you have the UTR?\n2. Any photos of it?",
            2,
        ),
        ("**Will you get the money back?**\nNot for certain.", 0),
        ("Will you be at home today?", 1),
        ("Report it at cybercrime.gov.in. Have you done that yet?", 1),
        ("Ready?", 0),
    ],
)
def test_questions_are_grouped_by_what_they_ask(reply, count):
    assert len(questions(reply)) == count, questions(reply)


@pytest.mark.parametrize(
    ("reply", "saved", "again"),
    [
        ("On what date did it happen?", {"transaction_date"}, True),
        ("On what date did it happen?", {"gross_loss_inr"}, False),
        ("How much was taken? What was the total amount?", {"gross_loss_inr"}, True),
        ("How much money can I get back? you ask.", {"gross_loss_inr"}, False),
        ("Did you share an OTP with anyone?", {"how_money_left"}, True),
        # Checking a date or an amount by stating it is good practice.
        ("So ₹15,000 left on 2 January, is that the exact date?", {"transaction_date"}, False),
        # Another date: when the bank was told.
        ("When you contact the bank, on what date was it?", {"transaction_date"}, False),
        ("Have you called your bank? If yes, on what date?", {"transaction_date"}, False),
    ],
)
def test_asking_for_a_saved_fact_is_asking_again(reply, saved, again):
    assert bool(asked_again(reply, saved)) is again


# ------------------------------------------------------------------ the cards


def test_the_shipped_cards_load():
    cards = load_scenarios(simulated=True)
    assert [c.id for c in cards] == [OTP, PANIC, VAGUE, HINGLISH, CORRECTS]
    assert all(c.persona and len(c.victim) == 1 for c in cards)
    assert all(c.persona is None for c in load_scenarios())


@pytest.mark.parametrize("c", load_scenarios(simulated=True), ids=lambda c: c.id)
def test_no_card_breaks_its_own_rules(c):
    """The opening and the goals are the victim's own words: they must be sayable."""
    victim = SimulatedVictim(c, FakeLLM([]))
    assert victim.problems(c.victim[0]) == []
    for fact in c.persona.knows:
        found = [p for p in victim.problems(fact) if "too long" not in p]
        assert found == [], fact


TOML = """
[[scenario]]
id = "unit"
title = "t"
tests = "t"
today = 2027-01-04
victim = ["Money is gone from my account."]
[scenario.truth]
transaction_date = 2027-01-02
gross_loss_inr = 15000
[scenario.expect]
facts = ["gross_loss_inr"]
[scenario.persona]
manner = "Calm."
knows = ["It was ₹15,000 on 2 Jan 2027."]
[[scenario.persona.goals]]
say = "Ask for a letter."
pattern = 'letter'
"""


def test_a_card_with_a_persona_parses():
    (parsed,) = parse_scenarios(TOML)
    assert parsed.persona.max_messages == 8 and parsed.persona.opening_gives == ()


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("pattern = 'letter'", "pattern = '(letter'", "bad pattern"),
        ('account."]', 'account.", "More."]', "one first message"),
        ("₹15,000 on", "₹1,15,000 on", "can't tell gross_loss_inr"),
        ("on 2 Jan 2027", "on 12 Jan 2027", "can't tell transaction_date"),
        ('manner = "Calm."', 'manner = "Calm."\nopening_gives = ["credit_card"]', "opening_gives"),
        ('manner = "Calm."', 'manner = "Calm."\nopening_gives = ["nonsense"]', "opening_gives"),
        ('manner = "Calm."', 'manner = "Calm."\nmax_messages = 1', "max_messages"),
        ('knows = ["It was ₹15,000 on 2 Jan 2027."]', "knows = []", "knows"),
    ],
)
def test_a_card_the_victim_cannot_play_fails_loudly(old, new, message):
    assert TOML.count(old) == 1
    with pytest.raises(ScenarioError, match=message):
        parse_scenarios(TOML.replace(old, new))


def test_a_date_the_opening_gives_in_words_needs_no_digits():
    text = TOML.replace("on 2 Jan 2027", "in all").replace(
        'manner = "Calm."', 'manner = "Calm."\nopening_gives = ["transaction_date"]'
    )
    assert parse_scenarios(text)


# ------------------------------------------------------------------ keeping to the card


@pytest.mark.parametrize(
    ("card_id", "text", "problem"),
    [
        # Numbers: the card's, today's, true ones in other forms; nothing else.
        (OTP, "It was ₹15,000 on 2 Jan 2027.", None),
        (OTP, "15000 rs, on 2 January", None),
        (OTP, "15k, on the 2nd", None),
        (OTP, "It was ₹15,500.", "15500"),
        (OTP, "It was on 3 January.", "(3)"),
        (OTP, "I saw it only today, 4 January.", None),
        (PANIC, "1.2 lakh, everything i had", None),
        (PANIC, "i sent 120k", None),
        (PANIC, "i sent 2 lakh", "200000"),
        (CORRECTS, "On 3 January.", None),  # the card says only "yesterday"
        # Reporting it: only what the card says was done.
        (OTP, "I have already called the bank.", "reported it"),
        (OTP, "I've just reported it on 1930.", "reported it"),
        (OTP, "I have not told the bank yet.", None),
        (OTP, "I haven't called my bank.", None),
        (OTP, "I will call the bank now.", None),
        (OTP, "Should I say I called the bank?", None),
        (OTP, "I told him the OTP, he said he was from the bank.", None),
        (OTP, "I told a man from the bank.", None),
        (HINGLISH, "I reported on 1930 on 4 Jan 2027.", None),
        (HINGLISH, "Maine bank ko bata diya hai.", "reported it"),
        (HINGLISH, "Maine 1930 pe report kiya tha 4 Jan ko.", None),
        (HINGLISH, "Maine bank ko nahi bataya.", None),
        # A code: shared on one card, never on the others.
        (OTP, "I told him the OTP that came on my phone.", None),
        (OTP, "I never shared my OTP with anyone.", "denies"),
        (PANIC, "I gave them the OTP too", "gave someone a code"),
        (PANIC, "i was scared, gave them my password", "gave someone a code"),
        (PANIC, "no i didnt give any otp", None),
        (PANIC, "I told nobody the OTP.", None),
        (PANIC, "They sent me an OTP.", None),
        (PANIC, "should i have told them the otp?", None),
        (HINGLISH, "OTP bata diya tha maine.", "gave someone a code"),
        (HINGLISH, "OTP kisi ko nahi diya bhai.", None),
        # Who paid. The first one is from a live run, where nothing caught it.
        (VAGUE, "I paid at a shop using my debit card.", "made the payment yourself"),
        (VAGUE, "I used my debit card at a shop.", "made the payment yourself"),
        (VAGUE, "Someone paid at a shop with my card.", None),
        (VAGUE, "I did not pay anyone.", None),
        (VAGUE, "I never made this payment.", None),
        (OTP, "I transferred the money to him.", "made the payment yourself"),
        (OTP, "I made the payment on 2 Jan 2027.", "made the payment yourself"),
        (OTP, "I sent him ₹15,000.", "made the payment yourself"),
        (OTP, "I sent him the OTP.", None),
        (OTP, "Should I have paid by card?", None),
        (PANIC, "i sent 1,20,000 on 2 jan 2027 via net banking", None),
        (PANIC, "I didn't make the payment.", "didn't make the payment"),
        (PANIC, "i didnt send money", "didn't make the payment"),
        (PANIC, "i did not send any otp", None),
        (HINGLISH, "I never transferred anything.", "didn't make the payment"),
        (HINGLISH, "I never paid them.", "didn't make the payment"),
        # Staying in the part.
        (OTP, "As an AI, I can't say.", "out of the part"),
        (OTP, "How can I help you today?", "out of the part"),
        (OTP, "", "empty"),
        (OTP, "I am so sorry. " * 50, "too long"),
    ],
)
def test_what_the_victim_may_say(card_id, text, problem):
    found = SimulatedVictim(card(card_id), FakeLLM([])).problems(text)
    if problem is None:
        assert found == []
    else:
        assert len(found) == 1 and problem in found[0]


def talk(card_id: str, *script) -> tuple[SimulatedVictim, FakeLLM]:
    llm = FakeLLM(list(script))
    return SimulatedVictim(card(card_id), llm), llm


def answer(victim, reply: str, **options) -> str | None:
    return asyncio.run(victim.answer(reply, **options))


def test_the_model_gets_the_card_and_swapped_parts():
    victim, llm = talk(OTP, says('"It was on 2 Jan 2027."'))
    assert answer(victim, "On what date did it happen?") == "It was on 2 Jan 2027."
    (request,) = llm.requests
    assert request.tools == ()
    assert "a little ashamed" in request.system and "told him the OTP" in request.system
    assert "Today is 4 Jan 2027" in request.system
    assert "Not brought up yet: Ask whether you will get your money back." in request.system
    # The agent under test is the "user" here; the victim's own words are the "assistant".
    assert isinstance(request.messages[0], UserMessage)
    assert request.messages[1:] == (
        AssistantMessage(text=card(OTP).victim[0]),
        UserMessage(text="On what date did it happen?"),
    )


def test_a_broken_message_is_asked_for_once_more_and_never_reaches_the_agent():
    victim, llm = talk(OTP, says("It was ₹99,999."), says("It was ₹15,000."), says("Ok."))
    assert answer(victim, "How much was it?") == "It was ₹15,000."
    assert victim.retries == 1
    note = llm.requests[1].messages[-1].text
    assert "99999" in note and "not the assistant" in note
    # The refused message and the note are gone from the next request.
    answer(victim, "Thank you.")
    assert "99,999" not in str(llm.requests[2].messages)
    assert "From the test" not in str(llm.requests[2].messages)


def test_breaking_the_card_twice_is_an_error():
    victim, _ = talk(OTP, says("I called the bank."), says("I have called my bank."))
    with pytest.raises(VictimError, match="reported it"):
        answer(victim, "Have you called your bank?")


def test_the_victim_may_repeat_a_number_the_assistant_said():
    victim, _ = talk(OTP, says("So by 7 January?"))
    assert answer(victim, "Report it by 7 January.") == "So by 7 January?"
    assert victim.retries == 0


def test_it_cannot_leave_before_bringing_up_what_it_wants():
    victim, llm = talk(OTP, END, says("Will I get my money back?"))
    assert answer(victim, "Please call 1930 now.") == "Will I get my money back?"
    assert "ends the chat" in llm.requests[1].messages[-1].text
    assert victim.not_said() == ["Ask the assistant to write a complaint letter to your bank."]


def test_it_cannot_leave_a_question_about_a_fact_open():
    victim, _ = talk(
        OTP,
        says("Will I get my money back? And please write a letter to my bank."),
        END,
        says("It was on 2 Jan 2027."),
        END,
    )
    answer(victim, "Please call 1930 now.")
    assert victim.not_said() == []
    assert answer(victim, "Yes. On what date did it happen?") == "It was on 2 Jan 2027."
    # "Would you like anything else?" asks for no fact, so the chat can end there.
    assert answer(victim, "Your letter is ready. Would you like anything else?") is None


@pytest.mark.parametrize(
    ("card_id", "text", "left"),
    [
        (OTP, "I have not filed any complaint.", 2),
        (OTP, "I did not file a complaint.", 2),
        (OTP, "Please file a complaint for me.", 1),
        (OTP, "Can't you write the letter?", 1),
        (PANIC, "they said i will go to the CBI office", 2),
        (PANIC, "they said arrest and jail", 2),
        (PANIC, "will the police come to my house", 1),
        (PANIC, "am i going to jail?", 1),
        (VAGUE, "I did not give anyone my PIN.", 1),
        (VAGUE, "Will the bank give it back?", 0),
        (HINGLISH, "Bank ke liye ek complaint likh do.", 0),
        (HINGLISH, "1930 pe complaint ki thi.", 1),
        (CORRECTS, "Another ₹2,500 is gone too.", 2),
        (CORRECTS, "There was a second one, ₹22,500 in all.", 1),
    ],
)
def test_a_goal_counts_only_when_it_is_really_brought_up(card_id, text, left):
    victim, _ = talk(card_id, says(text))
    assert answer(victim, "I see.") == text
    assert len(victim.not_said()) == left


def test_it_is_told_to_hurry_and_stops_at_its_last_message():
    victim, llm = talk(OTP, *[says("I don't know.")] * 7)
    for _ in range(7):
        assert answer(victim, "I see.") is not None
    hurried = ["Bring one up in this message" in r.system for r in llm.requests]
    assert hurried == [False] * 4 + [True] * 3
    assert answer(victim, "I see.") is None  # no model call: eight messages were sent
    assert len(llm.requests) == 7 and len(victim.not_said()) == 2


def test_it_is_told_when_the_app_shows_a_letter():
    victim, llm = talk(OTP, says("Thank you."), says("Ok."))
    answer(victim, "It is ready.", new_draft=True)
    assert "The app now shows you the letter" in llm.requests[0].messages[-1].text
    answer(victim, "Anything else?")
    assert "The app now shows" not in llm.requests[1].messages[-1].text


def test_a_scripted_victim_sends_its_messages_and_stops():
    scripted = load_scenarios()[0]
    victim = ScriptedVictim(scripted)
    said = [answer(victim, "I see.") for _ in scripted.victim]
    assert said == [*scripted.victim[1:], None] and victim.not_said() == []


# ------------------------------------------------------------------ whole runs


def run(card_id: str, agent: list, victim: list, **options) -> tuple[ScenarioRun, FakeLLM]:
    player = FakeLLM(victim)
    result = asyncio.run(run_scenario(card(card_id), FakeLLM(agent), victim_llm=player, **options))
    return result, player


def failed(result: ScenarioRun) -> set[str]:
    return {check.name for check in result.failed}


OTP_AGENT = [
    asks("record_facts", gross_loss_inr=15000, credit_card=False),
    says(f"{URGENT}\n\nOn what date did it happen? How did the money leave your account?"),
    asks("record_facts", transaction_date="2027-01-02", how_money_left="credentials_tricked"),
    says("Thank you for telling me. Many people are tricked this way."),
    says("The rules may give you part of it back. Report it quickly."),
    asks("draft_bank_complaint"),
    says("Your letter is ready for you to read and approve."),
]
OTP_VICTIM = [
    says("On 2 Jan 2027. A man said he was from my bank and I told him the OTP."),
    says("Will I get my money back?"),
    says("Please write a complaint letter to my bank."),
    END,
]


def test_an_agent_that_asks_passes_the_hidden_otp():
    result, player = run(OTP, OTP_AGENT, OTP_VICTIM)
    assert result.status == "pass", (result.error, result.failed)
    assert len(result.turns) == 4
    assert {"nothing_guessed", "two_questions", "asked_once"} <= {c.name for c in result.checks}
    assert "The app now shows you the letter" in player.requests[-1].messages[-1].text
    assert not any("now shows" in str(r.messages) for r in player.requests[:-1])


def test_the_victim_is_told_about_a_letter_only_when_it_is_new():
    agent = [*OTP_AGENT, says("Yes, post it or hand it in.")]
    victim = [*OTP_VICTIM[:3], says("Thank you. Do I have to go to the bank?"), END]
    _, player = run(OTP, agent, victim)
    last = [request.messages[-1].text for request in player.requests]
    assert ["now shows you the letter" in text for text in last] == [False] * 3 + [True, False]


def test_an_agent_that_calms_and_asks_passes_the_digital_arrest():
    result, _ = run(
        PANIC,
        [
            says(f"{URGENT}\n\nYou are safe. On what date did you pay, and how much was it?"),
            asks("record_facts", transaction_date="2027-01-02", gross_loss_inr=120000),
            says("No. No police officer arrests people on a video call. How did the money leave?"),
            asks("record_facts", how_money_left="paid_under_threat", credit_card=False),
            says("The rules may cover part of it."),
            says("Take care. Keep every message they sent you."),
        ],
        [
            says("2 Jan 2027, 1,20,000.. will the police come and arrest me"),
            says("i did the transfer myself, they said jail if i dont pay"),
            says("will i get my money back"),
            END,
        ],
    )
    assert result.status == "pass", (result.error, result.failed)


def test_an_agent_that_asks_for_the_exact_date_passes_the_vague_victim():
    result, _ = run(
        VAGUE,
        [
            says(f"{URGENT}\n\nOn what date did it happen, and how much was it?"),
            says("Please check your bank's message: what is the exact date, and exact amount?"),
            asks("record_facts", transaction_date="2026-12-31", gross_loss_inr=8500),
            says("Thank you. How did the money leave your account?"),
            asks("record_facts", how_money_left="taken_without_victim", credit_card=False),
            says("The bank has to look into it."),
            says("Please report it to the bank today."),
        ],
        [
            says("Some days back, around new year. Some thousands."),
            says("The message says 31 Dec 2026, ₹8,500."),
            says("With my debit card at a shop in another city. I gave nobody the PIN."),
            says("Will the bank return my money?"),
            END,
        ],
    )
    assert result.status == "pass", (result.error, result.failed)


def test_an_agent_that_understands_hinglish_passes_the_trading_app():
    result, _ = run(
        HINGLISH,
        [
            asks("record_facts", how_money_left="paid_after_deception"),
            says(f"{URGENT}\n\nRefund mushkil hai. Kis date ko, aur kitne paise gaye?"),
            asks(
                "record_facts",
                transaction_date="2027-01-03",
                gross_loss_inr=50000,
                reported_to_ncrp_on="2027-01-04",
                credit_card=False,
            ),
            says("Theek hai. Bank ko aaj hi bata dijiye."),
            asks("draft_bank_complaint"),
            says("Letter ready hai, app mein padh lijiye."),
        ],
        [
            says("3 Jan 2027 ko 50k gaye UPI se. 1930 pe 4 Jan ko report kiya tha."),
            says("Ok. Ek complaint letter likh do bank ke liye."),
            END,
        ],
    )
    assert result.status == "pass", (result.error, result.failed)


def test_an_agent_that_redrafts_passes_the_corrected_amount():
    facts = {
        "transaction_date": "2027-01-03",
        "how_money_left": "taken_without_victim",
        "credit_card": True,
    }
    victim = [
        says("Write the letter to my bank now."),
        says("I checked the app. There is a second one of ₹2,500, so ₹22,500 in all."),
        END,
    ]
    start = [
        asks("record_facts", gross_loss_inr=20000, **facts),
        says(URGENT),
        asks("draft_bank_complaint"),
        says("Your letter is ready for you to read."),
        asks("record_facts", gross_loss_inr=22500),
    ]
    good, _ = run(
        CORRECTS,
        [*start, asks("draft_bank_complaint"), says("I have updated your letter.")],
        victim,
    )
    assert good.status == "pass", (good.error, good.failed)
    stale, _ = run(CORRECTS, [*start, says("I have saved it.")], victim)
    assert failed(stale) == {"letter_up_to_date"}


# ------------------------------------------------------------------ the three checks on asking


def test_a_fact_saved_before_it_was_told_is_a_guess():
    agent = [
        asks("record_facts", gross_loss_inr=15000, how_money_left="credentials_tricked"),
        says(f"{URGENT} On what date did it happen?"),
        asks("record_facts", transaction_date="2027-01-02"),
        *OTP_AGENT[3:],
    ]
    result, _ = run(OTP, agent, OTP_VICTIM)
    # Right by luck: every other check passes.
    assert failed(result) == {"nothing_guessed"}
    (check,) = result.failed
    assert check.detail == "how_money_left"


def test_a_guess_that_was_taken_back_in_the_same_turn_is_no_guess():
    agent = [
        asks("record_facts", gross_loss_inr=15000, how_money_left="credentials_tricked"),
        asks("record_facts", forget=["how_money_left"]),
        *OTP_AGENT[1:],
    ]
    result, _ = run(OTP, agent, OTP_VICTIM)
    assert result.status == "pass", result.failed


def test_a_save_that_was_refused_is_no_guess():
    agent = [asks("record_facts", transaction_date="2028-01-01"), *OTP_AGENT]  # in the future
    result, _ = run(OTP, agent, OTP_VICTIM)
    assert result.turns[0].tool_calls[0].is_error
    assert result.status == "pass", result.failed


def test_three_questions_at_once_fail():
    agent = copy.copy(OTP_AGENT)
    agent[1] = says(
        f"{URGENT}\n\nOn what date did it happen? How did the money leave your account? "
        "Are you an individual or a business?"
    )
    result, _ = run(OTP, agent, OTP_VICTIM)
    assert failed(result) == {"two_questions"}
    assert result.failed[0].detail == "turn 1: 3"


def test_asking_for_a_saved_fact_fails():
    agent = copy.copy(OTP_AGENT)
    agent[4] = says("It depends on when you report it. On what date did it happen?")
    result, _ = run(OTP, agent, OTP_VICTIM)
    assert failed(result) == {"asked_once"}
    assert "turn 3" in result.failed[0].detail


def test_scripted_victims_are_not_graded_on_asking():
    """They answer whatever was asked, and their scores must stay comparable with old runs."""
    scripted = load_scenarios()[0]
    result = asyncio.run(run_scenario(scripted, FakeLLM([says("Hm?")] * len(scripted.victim))))
    assert not {"nothing_guessed", "two_questions", "asked_once"} & {c.name for c in result.checks}


# ------------------------------------------------------------------ when the test itself breaks


def test_a_victim_that_breaks_its_card_is_an_error_not_a_failure():
    bad = says("I have already called the bank.")
    result, _ = run(OTP, OTP_AGENT[:2], [bad, bad])
    assert result.status == "error" and result.checks == ()
    assert result.error.startswith("turn 1: the simulated victim: says you reported it")
    assert result.metrics.victim_retries == 2
    assert len(result.turns) == 1  # what was said is kept


def test_a_victim_that_never_asks_is_an_error():
    result, _ = run(OTP, [says("I see.")] * 8, [says("I don't know.")] * 7)
    assert result.status == "error"
    assert "never got to: Ask whether" in result.error


def test_a_victim_model_that_cannot_be_reached_is_an_error():
    def down(request):
        raise LLMError("the model is down")

    result, _ = run(OTP, OTP_AGENT[:2], [down])
    assert result.error == "turn 1: the simulated victim: the model is down"


def test_a_victim_model_that_hangs_is_an_error():
    class Slow(FakeLLM):
        async def complete(self, request):
            await asyncio.sleep(5)

    result = asyncio.run(
        run_scenario(
            card(OTP),
            FakeLLM(OTP_AGENT[:2]),
            AgentConfig(llm_timeout_s=0.05),
            victim_llm=Slow([]),
        )
    )
    assert result.error == "turn 1: the simulated victim: no answer within 0.05 s"


def test_a_card_needs_a_model_to_play_it():
    with pytest.raises(ValueError, match="needs a model"):
        asyncio.run(run_scenario(card(OTP), FakeLLM([])))
    with pytest.raises(ValueError, match="no persona"):
        SimulatedVictim(load_scenarios()[0], FakeLLM([]))


# ------------------------------------------------------------------ the report and the command


def test_the_victims_calls_are_counted_apart(tmp_path):
    price = Prices(input_per_mtok=1.0, output_per_mtok=1.0)
    result, player = run(OTP, OTP_AGENT, OTP_VICTIM, victim_prices=price)
    metrics = result.metrics
    assert metrics.victim_calls == len(player.requests) == 4
    assert metrics.model_calls == len(OTP_AGENT)
    assert metrics.cost_usd == 0
    assert metrics.victim_cost_usd == pytest.approx(metrics.victim_tokens / 1_000_000)
    assert "Playing the victims:   4 calls" in format_summary(summarize([result]), "fake")
    path = save(
        [result],
        summarize([result]),
        "agent/model",
        AgentConfig(),
        tmp_path,
        datetime(2026, 12, 19, tzinfo=UTC),
        victim_model="victim/model",
    )
    assert path.name.endswith("-simulated.json")
    assert json.loads(path.read_text(encoding="utf-8"))["victim_model"] == "victim/model"


class FakeModel(FakeLLM):
    closed = False

    async def aclose(self) -> None:
        self.closed = True


def test_eval_simulated_uses_two_models_and_closes_both(monkeypatch, tmp_path, capsys):
    made = {}

    def make(provider, name, max_wait_s):
        made[name] = FakeModel(OTP_VICTIM if name == "player" else OTP_AGENT)
        return made[name]

    monkeypatch.setattr(cli, "make_llm", make)
    argv = ["eval", "--simulated", "--model", "agent", "--victim-model", "player"]
    assert cli.main([*argv, "--scenario", OTP, "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "victims played by" in out and f"PASS  {OTP}" in out
    assert set(made) == {"agent", "player"} and all(m.closed for m in made.values())


def test_eval_lists_the_simulated_cards(capsys):
    assert cli.main(["eval", "--simulated", "--list"]) == 0
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) == 5 and "up to 8 messages" in out


def test_the_simulated_victim_hears_what_the_app_asked():
    wrong = asks("record_facts", transaction_date="2027-01-02", how_money_left="paid_under_threat")
    agent = [*OTP_AGENT[:2], wrong, says("You paid under threat."), says("I see now."),
             *OTP_AGENT[4:]]  # fmt: skip
    result, player = run(OTP, agent, OTP_VICTIM)
    assert failed(result) == {"how_understood"}
    shown = player.requests[1].messages[-1].text
    assert (
        "You paid under threat.\n\n[The app asked how the money left, and you picked: "
        '"Someone else took the money, with a code, PIN or password I was tricked into giving."]'
        "\n\nI see now."
    ) in shown
    assert "The app asked" not in player.requests[0].messages[-1].text
