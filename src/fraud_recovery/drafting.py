"""One place for every letter code writes: who writes each kind, where it goes, and whether a
waiting draft still says what the case file says.

The model can't write a letter. It asks for one by kind (the draft_bank_complaint and
draft_letter tools), optionally with the victim's story, and code does the rest:

1. the story is checked (story.py), and refused with the reasons if it fails;
2. the letter is written from the case file, or refused with the reason if it can't be sent
   now (too early, too late, a fact missing);
3. it goes into the outbox, where the victim reads and approves the exact text (outbox.py).

A draft keeps its story, so code can write it again later and see whether the facts have moved
on since (`stale`). The case file then marks it out of date, and the app won't let the victim
approve it.
"""

from collections.abc import Callable

from fraud_recovery.bank_letters import compensation_application, reply_to_bank
from fraud_recovery.case import Case
from fraud_recovery.ledger import for_letters
from fraud_recovery.letters import CantDraft, bank_complaint_of
from fraud_recovery.ombudsman import CONTACT_ID, ombudsman_complaint
from fraud_recovery.outbox import Draft, DraftKind, OutboxStatus, Proposal, propose
from fraud_recovery.safety import check_account, plain_text
from fraud_recovery.story import check_story

Writer = Callable[[Case, str | None], tuple[str, str]]

# The letters that take a story, and who writes each.
WRITERS: dict[DraftKind, Writer] = {
    DraftKind.OMBUDSMAN_COMPLAINT: ombudsman_complaint,
    DraftKind.REPLY_TO_BANK: reply_to_bank,
    DraftKind.COMPENSATION_APPLICATION: compensation_application,
}
# None: the victim's bank, whose address they take from its official website or app.
RECIPIENTS: dict[DraftKind, str | None] = {DraftKind.OMBUDSMAN_COMPLAINT: CONTACT_ID}
TOOL = {DraftKind.BANK_COMPLAINT: "draft_bank_complaint"} | dict.fromkeys(WRITERS, "draft_letter")


def write(case: Case, kind: DraftKind, story: str | None = None) -> tuple[str, str]:
    """The subject and body of a letter of this kind for the case as it is now."""
    if kind is DraftKind.BANK_COMPLAINT:
        return bank_complaint_of(case)
    return WRITERS[kind](case, story)


def save_letter(case: Case, kind: DraftKind, story: str | None) -> tuple[Proposal, list[str]]:
    """Write a letter into the outbox, unless the same text is waiting there already.

    Returns the draft and the ids of the drafts it replaced. Raises CantDraft, and saves
    nothing, if the story fails its checks or the letter can't be written now.
    """
    if kind is DraftKind.BANK_COMPLAINT:
        raise ValueError("the bank complaint has no story: use letters.save_bank_complaint")
    cleaned = plain_text(story or "").strip() or None
    # Checked as the model wrote it: a contact hidden by formatting marks shows only there.
    if story is not None and cleaned is not None and (problems := check_story(story, case)):
        raise CantDraft(f"the story {'; and it '.join(problems)}")
    story = cleaned
    subject, body = write(case, kind, story)
    # The confirmed payments' references and receivers are the only values let through (the gate
    # would read some as phone numbers); the story above was checked with no exception.
    found = for_letters(case)
    allowed = found.values() if found else frozenset()
    if problems := check_account(f"{subject}\n{body}", allowed):  # a bug in code, if ever
        raise CantDraft(f"the letter {'; and it '.join(problems)}")
    for draft in case.outbox:
        waiting = draft.kind is kind and draft.status is OutboxStatus.PROPOSED
        if waiting and (draft.subject, draft.body) == (subject, body):
            return draft, []
    letter = Draft(
        kind=kind, to_contact_id=RECIPIENTS.get(kind), subject=subject, body=body, story=story
    )
    return propose(case.outbox, letter)


def stale(case: Case, draft: Proposal) -> str | None:
    """Why a draft no longer fits the case, or None if code would write the same text today."""
    try:
        text = write(case, draft.kind, draft.story)
    except CantDraft as exc:
        return f"it can't be sent now: {exc}"
    if text != (draft.subject, draft.body):
        return f"the facts changed; draft it again with {TOOL[draft.kind]}"
    return None
