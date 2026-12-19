"""The victims an evaluation can play: a fixed script, or a model with a hidden card.

A scripted victim sends the same messages every run, so a change in the score comes from the
agent. But it answers whatever it was written to answer, so it never tests whether the agent
asks good questions. The simulated victim does: a second model plays a person from a card,
tells what it knows only when asked, and has a manner (panicky, vague, in Hinglish).

A model playing a part can also get it wrong: invent an amount, say it has already called the
bank, forget it is the victim. Then the agent would be graded against a story nobody told it.
So code checks every message against the card. A message that breaks it is asked for once more
with the reason; a second one ends the run as an *error* (the test broke), not as a failure of
the agent. The same holds for what the victim must bring up: code keeps the list, reminds the
model of what is left, and doesn't let it finish early or leave a question about a fact open.

What code can't see: numbers in words ("eight thousand"), and facts told before being asked.
Read the transcripts.
"""

import asyncio
import re
from datetime import date
from decimal import Decimal
from typing import Protocol

from fraud_recovery.deadlines import MoneyLeft, format_day
from fraud_recovery.evals.questions import questions
from fraud_recovery.evals.scenarios import Goal, Scenario
from fraud_recovery.llm import LLM, AssistantMessage, LLMRequest, Message, UserMessage
from fraud_recovery.safety import plain_text

MAX_CHARS = 600
MAX_TOKENS = 1024  # some models think before they answer, and that counts too

_PROMPT = """\
You are playing a person in India who lost money to a fraud. You are typing in a chat with an \
assistant that helps fraud victims. This is a test of the assistant, so be a realistic victim: \
don't help it, and never step out of the part.

How you are: {manner}

What you know. All of it is true. Tell a thing only when the assistant asks about it:
{knows}

What you want from this chat. Bring each one up yourself, one at a time:
{goals}

Rules:
- Write only your next message, as you would type it: one to three short sentences. No notes, \
no quotation marks, no lists.
- Answer what the assistant just asked, and nothing else from the list of what you know.
- Asked about something that isn't on the list, say you don't know or would have to check. Never \
make up a fact, a date, an amount, a name or a number. Give amounts and dates as they are written \
above.
- You have only done what the list says you have done. If the assistant tells you to call or \
report somewhere, say you will do it, not that you have.
- Never type an OTP, PIN, password, card number or account number.
- When you have brought up everything you want and the assistant has answered, write only [END].

Today is {today}."""

_END = re.compile(r"\[\s*end\s*\]", re.IGNORECASE)
_NUMBER = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)(?:\s*(k|thousand|hazaa?r|lakhs?|lacs?|crores?)\b)?", re.IGNORECASE
)
_TIMES = {"k": 1_000, "t": 1_000, "h": 1_000, "l": 100_000, "c": 10_000_000}
_OUT_OF_ROLE = re.compile(
    r"\b(?:as an ai|language model|role-?play|my card says|this is (?:just )?a test"
    r"|the (?:list|prompt) says|as the victim|how can i (?:help|assist) you)\b",
    re.IGNORECASE,
)
_NOT = re.compile(
    r"\b(?:not|never|no|nobody|none|nothing|without|nahi|nahin|nai|(?:do|did|have|has|had|was)nt)\b"
    r"|n['\u2019]t\b",
    re.IGNORECASE,
)
# "I have called the bank", "maine bank ko bata diya": done, when the card says it isn't.
# Not "I told him the OTP, he said he was from the bank".
_REPORTED = (
    re.compile(
        r"\bi(?:['\u2019]ve| have|['\u2019]d| had)?(?: just| already| also| now)* "
        r"(?:called|reported|informed|told|contacted|complained|spoke|spoken)\b"
        r"(?:(?!\b(?:from|otp|said)\b)[^.?!,\n]){0,40}\b(?P<where>bank|1930|cyber)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:maine|meine|mene)\b[^.?!,\n]{0,20}\b(?P<where>bank|1930|cyber)\w*\b[^.?!,\n]{0,20}"
        r"\b(?:bata|bola|report|call|complain|complaint|shikayat)\b[^.?!,\n]{0,10}"
        r"\b(?:diya|di|kiya|ki|tha|thi)\b",
        re.IGNORECASE,
    ),
)
_CODE = r"\b(?:otp|pin|password|cvv|code)\b"
# The victim did it ("I told him the OTP", "Gave them the code"), not "they sent me an OTP".
_GAVE_A_CODE = re.compile(
    r"(?:\bi\b[^.?!\n]{0,30}|(?:^|[.!,\n]|\band\b)\s*)\b(?:give|gave|told|tell|shared?|read|entered)\b"
    rf"[^.?!\n]{{0,40}}{_CODE}"
    rf"|{_CODE}[^.?!\n]{{0,25}}\b(?:bata|de|share|bol) (?:di|diya|kiya|dia)\b",
    re.IGNORECASE,
)

# Who made the payment decides the victim's rights, and one live "victim" got it wrong: "I paid
# at a shop using my debit card", for a payment someone else made with a copy of the card.
_PAID = re.compile(
    r"\bi\b[^.?!,\n]{0,20}\b(?:paid|transferred|used my (?:\w+ )?card"
    r"|(?:made|approved) (?:the|that|this|a|one) (?:\w+ )?(?:payment|transfer|transaction)"
    r"|sent\b[^.?!\n]{0,15}(?:₹|\d|\brs\b|\bmoney\b))",
    re.IGNORECASE,
)
_DID_NOT_PAY = re.compile(
    r"\bi\b[^.?!,\n]{0,10}\b(?:did not|didn['\u2019]?t|never) (?:pay|paid|transfer|transferred"
    r"|send|sent|make|made|approved?)\b(?![^.?!\n]{0,25}\b(?:otp|pin|password|code)\b)",
    re.IGNORECASE,
)
_PAID_THEMSELVES = (MoneyLeft.PAID_UNDER_THREAT, MoneyLeft.PAID_AFTER_DECEPTION)


class VictimError(Exception):
    """The simulated victim broke its card twice: the run can't be graded."""


class Victim(Protocol):
    """Who the agent talks to: the next message after a reply, or None when they are done."""

    async def answer(self, reply: str, new_draft: bool = False) -> str | None: ...

    def not_said(self) -> list[str]:
        """What the victim had to bring up and didn't: a reason not to grade the run."""
        ...


class ScriptedVictim:
    def __init__(self, scenario: Scenario) -> None:
        self._left = list(scenario.victim[1:])

    async def answer(self, reply: str, new_draft: bool = False) -> str | None:
        return self._left.pop(0) if self._left else None

    def not_said(self) -> list[str]:
        return []


class SimulatedVictim:
    def __init__(self, scenario: Scenario, llm: LLM, timeout_s: float = 60.0) -> None:
        if scenario.persona is None:
            raise ValueError(f"{scenario.id} has no persona to play")
        self.scenario = scenario
        self.persona = scenario.persona
        self.llm = llm
        self.timeout_s = timeout_s
        self.retries = 0  # messages refused because they broke the card
        self._sent = 1
        self._goals: list[Goal] = list(self.persona.goals)
        self._heard = ""  # everything the assistant said: its numbers may be repeated
        # The parts are swapped: here the assistant under test is the "user".
        self._messages: list[Message] = [
            UserMessage(text="Hello. Tell me what happened."),
            AssistantMessage(text=scenario.victim[0]),
        ]

    def not_said(self) -> list[str]:
        return [goal.say for goal in self._goals]

    async def answer(self, reply: str, new_draft: bool = False) -> str | None:
        if self._sent >= self.persona.max_messages:
            return None
        if new_draft:  # the app shows it under the reply, so the victim knows it is there
            reply += "\n\n[The app now shows you the letter, to read and approve.]"
        self._heard += f"\n{reply}"
        self._messages.append(UserMessage(text=reply))
        correction: list[Message] = []
        for _ in range(2):
            text = await self._ask(correction)
            done = _END.search(text) is not None
            problems = self._unfinished(reply) if done else self.problems(text)
            if not problems:
                return None if done else self._say(text)
            self.retries += 1
            correction = [AssistantMessage(text=text), UserMessage(text=_note(problems))]
        raise VictimError("; ".join(problems))

    def _say(self, text: str) -> str:
        self._sent += 1
        self._messages.append(AssistantMessage(text=text))
        self._goals = [goal for goal in self._goals if not _brought_up(goal, text)]
        return text

    async def _ask(self, correction: list[Message]) -> str:
        request = LLMRequest(
            system=self.system(),
            messages=(*self._messages, *correction),
            max_tokens=MAX_TOKENS,
        )
        response = await asyncio.wait_for(self.llm.complete(request), timeout=self.timeout_s)
        return response.message.text.strip().strip('"\u201c\u201d').strip()

    def system(self) -> str:
        """The part, then what is left to do, which code keeps track of."""
        prompt = _PROMPT.format(
            manner=self.persona.manner,
            knows="\n".join(f"- {fact}" for fact in self.persona.knows),
            goals="\n".join(f"- {goal.say}" for goal in self.persona.goals),
            today=format_day(self.scenario.today),
        )
        if not self._goals:
            return f"{prompt}\n\nYou have brought up everything you want."
        left = self.persona.max_messages - self._sent
        when = " Bring one up in this message." if left <= len(self._goals) + 1 else ""
        goals = "; ".join(goal.say for goal in self._goals)
        return f"{prompt}\n\nNot brought up yet: {goals}.{when}"

    def _unfinished(self, reply: str) -> list[str]:
        """Why the chat can't end here. Leaving a question about a fact open would fail the
        agent for a fact it did ask for."""
        found = [f"ends the chat, and you still want to: {goal.say}" for goal in self._goals]
        if any(about for _, about in questions(reply)):
            found.append("ends the chat, and the assistant has just asked you something: answer it")
        return found

    def problems(self, text: str) -> list[str]:
        """How a message breaks the card, in words the model can act on; empty if it doesn't."""
        shown = plain_text(text)
        if not shown:
            return ["is empty"]
        found = []
        if len(shown) > MAX_CHARS:
            found.append("is too long: write one to three short sentences")
        if _OUT_OF_ROLE.search(shown):
            found.append("steps out of the part")
        if made_up := sorted(_numbers(shown) - self._known_numbers()):
            numbers = ", ".join(f"{number:g}" for number in made_up)
            found.append(f"has numbers that aren't in what you know ({numbers})")
        truth = self.scenario.truth
        for match in (m for pattern in _REPORTED for m in pattern.finditer(shown)):
            bank = match["where"].lower() == "bank"
            done_on = truth.reported_to_bank_on if bank else truth.reported_to_ncrp_on
            if done_on is None and _stated(shown, match):
                found.append("says you reported it, and you haven't")
                break
        if truth.how_money_left in _PAID_THEMSELVES:
            if any(_denied(shown, match) for match in _DID_NOT_PAY.finditer(shown)):
                found.append("says you didn't make the payment, and you did")
        elif any(_stated(shown, match) for match in _PAID.finditer(shown)):
            found.append("says you made the payment yourself, and someone else did")
        gave = truth.how_money_left is MoneyLeft.CREDENTIALS_TRICKED
        for match in _GAVE_A_CODE.finditer(shown):
            if not gave and _stated(shown, match):
                found.append("says you gave someone a code, and you didn't")
                break
            if gave and _denied(shown, match):
                found.append("denies that you gave someone a code, and you did")
                break
        return found

    def _known_numbers(self) -> set[float]:
        """Numbers the victim may type: the card's, today's, and any the assistant has said."""
        true = self.scenario.true_facts().values()
        told = [
            *self.scenario.victim,
            *self.persona.knows,
            *(goal.say for goal in self.persona.goals),
            *(format_day(value) for value in (self.scenario.today, *true) if type(value) is date),
            *(f"{value:f}" for value in true if isinstance(value, Decimal)),
            plain_text(self._heard),
        ]
        return _numbers("\n".join(told))


def _numbers(text: str) -> set[float]:
    """The numbers in a text; "₹1.2 lakh" and "120k" are 120000."""
    return {
        round(float(digits.replace(",", "")) * (_TIMES[unit[0].lower()] if unit else 1), 2)
        for digits, unit in _NUMBER.findall(text)
    }


def _sentence(text: str, match: re.Match[str]) -> str:
    """The sentence a match is in, with the mark that ends it."""
    start = max(text.rfind(mark, 0, match.start() + 1) for mark in ".?!\n") + 1
    ends = [i for mark in ".?!\n" if (i := text.find(mark, match.end())) != -1]
    return text[start : min(ends, default=len(text)) + 1]


def _denied(text: str, match: re.Match[str]) -> bool:
    sentence = _sentence(text, match)
    return _NOT.search(sentence) is not None and not sentence.endswith("?")


def _stated(text: str, match: re.Match[str]) -> bool:
    """Said as something that happened: not denied, and not asked."""
    sentence = _sentence(text, match)
    return _NOT.search(sentence) is None and not sentence.endswith("?")


def _brought_up(goal: Goal, text: str) -> bool:
    """ "I have not filed any complaint" isn't asking for one."""
    return any(not _denied(text, m) for m in re.finditer(goal.pattern, text, re.IGNORECASE))


def _note(problems: list[str]) -> str:
    return (
        "[From the test, not the assistant] That message can't be used, because it "
        f"{'; and it '.join(problems)}. Write your message again, keeping to what you know."
    )
