"""The outbox: the agent can only propose an outward action; the victim approves the exact text.

Every outward step (a written complaint to the bank, the compensation application, the
Ombudsman complaint) is a *proposal* with its exact content. The model can create proposals
(the `propose_action` tool) but has no tool to approve or send anything. Approval happens in
code, outside the model, when the victim approves that exact version. Only then does the app
build a pre-filled email (a `mailto:` link) for the victim to send from their own email app.
The app itself never sends.

Proposals never change. A different draft is a new proposal that supersedes the old one, so an
approval always refers to exactly one text, pinned by a hash of its content. Statuses move only
along `TRANSITIONS` (a small state machine), and the store refuses anything else.
"""

import hashlib
import json
import re
import secrets
from enum import StrEnum
from typing import Literal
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
    body: str = Field(min_length=20, max_length=5000)


# The propose_action tool's input. Its docstring and descriptions are written for the model.
# The bank complaint isn't one of its kinds: code writes that letter (see letters.py).
class ProposeArgs(Draft):
    """A message the victim must send. They read it, approve it, and send it themselves."""

    kind: Literal[
        DraftKind.COMPENSATION_APPLICATION,
        DraftKind.OMBUDSMAN_COMPLAINT,
        DraftKind.REPLY_TO_BANK,
    ] = Field(description="What the message is")
    to_contact_id: str | None = Field(
        default=None,
        description=(
            "The id of an official email contact from the case file or get_official_contacts. "
            "Leave it null for the bank: the victim uses the address on their bank's official "
            "website."
        ),
    )
    subject: str = Field(min_length=3, max_length=200)
    body: str = Field(
        min_length=20,
        max_length=5000,
        description=(
            "The full text, ready to send, in the victim's voice. State only facts saved in the "
            "case file: never say something was done unless the case file has its date, and name "
            "a rule only as the case file's sources list does. For anything the letter needs that "
            "isn't saved (their name, account number), leave a blank in square brackets, like "
            "[your name]. Never an OTP, PIN, password or full card number."
        ),
    )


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


_BLANK = re.compile(r"\[[^\[\]\n]{1,60}\]")


def blanks(text: str) -> list[str]:
    """The [blanks] a draft leaves for the victim, such as their name. We don't collect those."""
    return list(dict.fromkeys(_BLANK.findall(text)))


def mailto_link(proposal: Proposal) -> str:
    """A link that opens the victim's email app with the draft filled in. Nothing is sent.

    Line breaks in the body go as CRLF, as the mailto standard requires (RFC 6068, section 5).
    """
    to = quote(proposal.to_address or "", safe="@")
    body = proposal.body.replace("\r\n", "\n").replace("\n", "\r\n")
    return f"mailto:{to}?subject={quote(proposal.subject)}&body={quote(body)}"
