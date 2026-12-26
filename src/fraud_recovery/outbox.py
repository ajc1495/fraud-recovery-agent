"""The outbox: the agent can only propose an outward action; the victim approves the exact text.

Every outward step (a written complaint to the bank, the compensation application, the
Ombudsman complaint) is a *proposal* with its exact content. Code writes each one from the case
file when the model asks for it (drafting.py); the model has no tool to approve or send anything.
Approval happens in code, outside the model, when the victim approves that exact version. Only
then does the app build a pre-filled email (a `mailto:` link) for the victim to send from their
own email app. The app itself never sends.

Proposals never change. A different draft is a new proposal that supersedes the old one, so an
approval always refers to exactly one text, pinned by a hash of its content. Statuses move only
along `TRANSITIONS` (a small state machine), and the store refuses anything else.
"""

import hashlib
import json
import re
import secrets
from enum import StrEnum
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field

from fraud_recovery.contacts import ContactKind, load_contact_book


class DraftKind(StrEnum):
    BANK_COMPLAINT = "bank_complaint"
    COMPENSATION_APPLICATION = "compensation_application"
    OMBUDSMAN_COMPLAINT = "ombudsman_complaint"
    REPLY_TO_BANK = "reply_to_bank"


class OutboxStatus(StrEnum):
    PROPOSED = "proposed"  # waiting for the victim
    APPROVED = "approved"  # the victim approved this exact text; not sent yet
    REJECTED = "rejected"  # the victim said no
    SUPERSEDED = "superseded"  # replaced by a newer draft of the same kind
    SENT = "sent"  # the victim says they sent it


TRANSITIONS: dict[OutboxStatus, frozenset[OutboxStatus]] = {
    OutboxStatus.PROPOSED: frozenset(
        {OutboxStatus.APPROVED, OutboxStatus.REJECTED, OutboxStatus.SUPERSEDED}
    ),
    OutboxStatus.APPROVED: frozenset({OutboxStatus.SENT}),
    OutboxStatus.REJECTED: frozenset(),
    OutboxStatus.SUPERSEDED: frozenset(),
    OutboxStatus.SENT: frozenset(),
}


class OutboxError(ValueError):
    """A proposal or a status change was refused; the message says why."""


def check_transition(old: OutboxStatus, new: OutboxStatus) -> None:
    if new not in TRANSITIONS[old]:
        article = "an" if old[0] in "aeiou" else "a"
        raise OutboxError(f"{article} {old} draft can't become {new}")


class Proposal(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    kind: DraftKind
    to_contact_id: str | None
    subject: str
    body: str
    status: OutboxStatus = OutboxStatus.PROPOSED
    # The victim's words in the letter, as the model wrote them and code checked them (story.py),
    # so code can write the letter again when the facts change. Part of `body`, so not hashed.
    story: str | None = None

    @property
    def content_hash(self) -> str:
        """What the victim approves: the recipient, subject and body, exactly."""
        content = json.dumps([self.to_contact_id, self.subject, self.body], ensure_ascii=False)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @property
    def to_address(self) -> str | None:
        if self.to_contact_id is None:
            return None
        return load_contact_book().contact(self.to_contact_id).value


class Draft(BaseModel):
    """The content of a new proposal: what it is, who it goes to, and the exact text."""

    model_config = ConfigDict(extra="forbid")

    kind: DraftKind
    to_contact_id: str | None = None
    subject: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=20, max_length=6000)
    story: str | None = None


def propose(outbox: list[Proposal], args: Draft) -> tuple[Proposal, list[str]]:
    """Add a new draft to the outbox. Older pending drafts of the same kind are superseded.

    Returns the new proposal and the ids it superseded. Raises OutboxError for a recipient that
    isn't an allowlisted email contact.
    """
    if args.to_contact_id is not None:
        book = load_contact_book()
        if args.to_contact_id not in book.contacts:
            emails = [c.id for c in book.contacts.values() if c.kind is ContactKind.EMAIL]
            raise OutboxError(
                f"unknown contact {args.to_contact_id!r}; official email contacts: "
                f"{', '.join(emails)}, or null for the bank"
            )
        if book.contact(args.to_contact_id).kind is not ContactKind.EMAIL:
            raise OutboxError(f"{args.to_contact_id} is not an email address")
    superseded = []
    for i, old in enumerate(outbox):
        if old.kind is args.kind and old.status is OutboxStatus.PROPOSED:
            outbox[i] = old.model_copy(update={"status": OutboxStatus.SUPERSEDED})
            superseded.append(old.id)
    taken = {p.id for p in outbox}
    new_id = secrets.token_hex(3)
    while new_id in taken:
        new_id = secrets.token_hex(3)
    proposal = Proposal(id=new_id, **args.model_dump())
    outbox.append(proposal)
    return proposal, superseded


# Up to 80 characters: the longest blank code writes is 64 ("[reference of each transaction, ...]").
_BLANK = re.compile(r"\[[^\[\]\n]{1,80}\]")


def blanks(text: str) -> list[str]:
    """The [blanks] a draft leaves for the victim, such as their name. We don't collect those."""
    return list(dict.fromkeys(_BLANK.findall(text)))


def without_blanks(text: str) -> str:
    """The text with each [blank] replaced by a space: what it says before the victim fills in."""
    return _BLANK.sub(" ", text)


def mailto_link(proposal: Proposal, with_body: bool = True) -> str:
    """A link that opens the victim's email app with the draft filled in. Nothing is sent.

    Line breaks in the body go as CRLF, as the mailto standard requires (RFC 6068, section 5).
    """
    to = quote(proposal.to_address or "", safe="@")
    link = f"mailto:{to}?subject={quote(proposal.subject)}"
    if not with_body:
        return link
    body = proposal.body.replace("\r\n", "\n").replace("\n", "\r\n")
    return f"{link}&body={quote(body)}"
