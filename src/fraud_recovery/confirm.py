"""The one fact the victim confirms themselves: how the money left.

It decides which rules cover the victim and what their letter says ("I made this payment
myself"). In live runs the model read it wrongly in 6 of 32 saves, while amounts and dates were
never wrong: those the victim states, but this one the model has to judge. A victim who said
"he scared me into sharing an OTP" was saved as having paid under threat.

So the model only suggests it. Code asks the victim, in plain words, right after the reply that
saved it, and the victim's answer has the last word:

- no letter written by code says how the money left until the victim has confirmed it;
- nothing can be approved while the question is open (commands.py);
- when the victim confirms it, code rewrites the waiting letters to say it;
- when the victim corrects it, the other letters waiting are withdrawn, and the agent is told, so
  it can correct its advice and draft them again: a story written on the wrong reading may still
  describe it, in words no pattern catches.

If the model saved nothing, finding out stays its job. The app asks, without a suggestion, only
when the victim is about to approve the bank letter. "I'm not sure" is a valid answer: the letter
then leaves it out.
"""

from dataclasses import dataclass

from fraud_recovery.case import Case
from fraud_recovery.deadlines import MoneyLeft
from fraud_recovery.drafting import save_letter, stale
from fraud_recovery.letters import CantDraft, bank_complaint_of, save_bank_complaint
from fraud_recovery.outbox import DraftKind, OutboxStatus, Proposal

FACT = "how_money_left"

# In the victim's own voice: they say yes to one, and the agent gets it as their message.
STATEMENTS = {
    MoneyLeft.TAKEN_WITHOUT_VICTIM: (
        "Someone else took the money. I gave nobody a code, PIN or password."
    ),
    MoneyLeft.CREDENTIALS_TRICKED: (
        "Someone else took the money, with a code, PIN or password I was tricked into giving."
    ),
    MoneyLeft.PAID_UNDER_THREAT: "I made the payment myself, because someone threatened me.",
    MoneyLeft.PAID_AFTER_DECEPTION: (
        "I made the payment myself, because someone lied to me (a fake investment, job, sale or "
        "refund)."
    ),
}
NOT_SURE = "I'm not sure, or it was something else."


@dataclass(frozen=True)
class Answer:
    """What the victim answered, and what changed because of it."""

    suggested: MoneyLeft | None  # what the model had saved
    answer: MoneyLeft | None  # None: not sure
    letter: Proposal | None = None  # the bank complaint, written again with the answer
    withdrawn: tuple[str, ...] = ()  # drafts that may say it wrongly
    rewritten: tuple[str, ...] = ()  # the other letters, written again with the answer

    @property
    def changed(self) -> bool:
        return self.answer != self.suggested


def needs_answer(case: Case, for_letter: bool = False) -> bool:
    """Whether the app should ask the victim now: the model saved a reading they haven't
    confirmed. `for_letter`: they are about to approve the bank letter, so ask even if the model
    saved nothing, unless they already said they aren't sure."""
    if FACT in case.known:
        return not case.confirmed(FACT)
    return for_letter and FACT not in case.answers


def says_the_same(case: Case, draft: Proposal) -> bool:
    """Whether a bank complaint draft has exactly the text code writes for the case now: its
    facts and its confirmed payments (letters.bank_complaint_of)."""
    return (draft.subject, draft.body) == bank_complaint_of(case)


def letter_is_current(case: Case) -> bool:
    """Whether a waiting bank complaint has every fact it may state (true if none is waiting)."""
    return all(
        says_the_same(case, draft)
        for draft in case.outbox
        if draft.kind is DraftKind.BANK_COMPLAINT and draft.status is OutboxStatus.PROPOSED
    )


def apply_answer(case: Case, answer: MoneyLeft | None) -> Answer:
    """Save the victim's answer and bring the drafts in line with it."""
    suggested: MoneyLeft | None = case.known.get(FACT)
    case.answer(FACT, answer)
    letter = None if letter_is_current(case) else save_bank_complaint(case)[0]
    withdrawn, rewritten = [], []
    corrected = suggested is not None and answer != suggested
    for i, draft in enumerate(list(case.outbox)):
        if draft.kind is DraftKind.BANK_COMPLAINT or draft.status is not OutboxStatus.PROPOSED:
            continue
        if corrected:
            case.outbox[i] = draft.model_copy(update={"status": OutboxStatus.SUPERSEDED})
            withdrawn.append(draft.id)
        elif stale(case, draft):
            try:
                rewritten.append(save_letter(case, draft.kind, draft.story)[0].id)
            except CantDraft:  # left as it is: the case file marks it out of date
                pass
    return Answer(suggested, answer, letter, tuple(withdrawn), tuple(rewritten))


def follow_up(answer: Answer) -> str | None:
    """The victim's answer as a message to the agent, when it changes the case. A plain "yes"
    needs no reply, so it costs no model call."""
    if not answer.changed:
        return None
    if answer.answer is None:
        return "I'm not sure how the money left my account."
    text = f"I checked this in the app: {STATEMENTS[answer.answer]} What does that mean for me?"
    if answer.withdrawn:
        text += " Please write the other message you drafted for me again."
    return text
