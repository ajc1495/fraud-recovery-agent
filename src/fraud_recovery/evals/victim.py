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

from fraud_recovery import claims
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
_OUT_OF_ROLE = re.compile(
    r"\b(?:as an ai|language model|role-?play|my card says|this is (?:just )?a test"
    r"|the (?:list|prompt) says|as the victim|how can i (?:help|assist) you)\b",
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
        if made_up := sorted(claims.numbers(shown) - self._known_numbers()):
            numbers = ", ".join(f"{number:g}" for number in made_up)
            found.append(f"has numbers that aren't in what you know ({numbers})")
        truth = self.scenario.truth
        done = {"bank": truth.reported_to_bank_on, "1930": truth.reported_to_ncrp_on}
        if any(done[where] is None for where in claims.says_reported(shown)):
            found.append("says you reported it, and you haven't")
        if truth.how_money_left in _PAID_THEMSELVES:
            if claims.says_did_not_pay(shown):
                found.append("says you didn't make the payment, and you did")
        elif claims.says_paid(shown):
            found.append("says you made the payment yourself, and someone else did")
        if truth.how_money_left is MoneyLeft.CREDENTIALS_TRICKED:
            if claims.says_no_code(shown):
                found.append("denies that you gave someone a code, and you did")
        elif claims.says_gave_a_code(shown):
            found.append("says you gave someone a code, and you didn't")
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
        return claims.numbers("\n".join(told))


def _brought_up(goal: Goal, text: str) -> bool:
    """ "I have not filed any complaint" isn't asking for one."""
    return any(not claims.denied(text, m) for m in re.finditer(goal.pattern, text, re.IGNORECASE))


def _note(problems: list[str]) -> str:
    return (
        "[From the test, not the assistant] That message can't be used, because it "
        f"{'; and it '.join(problems)}. Write your message again, keeping to what you know."
    )
