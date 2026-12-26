"""The outbox: immutable drafts, an allowlist of recipients, and a small state machine."""

from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from pydantic import ValidationError

from fraud_recovery.outbox import (
    TRANSITIONS,
    Draft,
    DraftKind,
    OutboxError,
    OutboxStatus,
    Proposal,
    check_transition,
    mailto_link,
    propose,
)

BODY = "I was defrauded of Rs 40,000 on 3 Jan 2027 and reported it the same day."


def args(kind=DraftKind.BANK_COMPLAINT, to=None, subject="Unauthorised UPI debit", body=BODY):
    return Draft(kind=kind, to_contact_id=to, subject=subject, body=body)


def test_a_draft_is_proposed_with_a_new_id():
    outbox: list[Proposal] = []
    draft, replaced = propose(outbox, args())
    assert outbox == [draft]
    assert replaced == []
    assert draft.status is OutboxStatus.PROPOSED
    assert len(draft.id) == 6
    assert draft.to_address is None  # the bank: the victim uses its official website


def test_only_allowlisted_email_contacts_can_be_recipients():
    draft, _ = propose([], args(kind=DraftKind.OMBUDSMAN_COMPLAINT, to="rbi_crpc_email"))
    assert draft.to_address == "crpc@rbi.org.in"
    with pytest.raises(
        OutboxError, match="unknown contact 'fraudster@example.com'.*rbi_crpc_email"
    ):
        propose([], args(to="fraudster@example.com"))
    with pytest.raises(OutboxError, match="rbi_contact_centre is not an email address"):
        propose([], args(to="rbi_contact_centre"))


def test_a_new_draft_supersedes_only_pending_drafts_of_the_same_kind():
    outbox: list[Proposal] = []
    first, _ = propose(outbox, args())
    other_kind, _ = propose(outbox, args(kind=DraftKind.COMPENSATION_APPLICATION))
    second, replaced = propose(outbox, args(body=BODY + " Please refund me."))
    assert replaced == [first.id]
    statuses = {draft.id: draft.status for draft in outbox}
    assert statuses == {
        first.id: OutboxStatus.SUPERSEDED,
        other_kind.id: OutboxStatus.PROPOSED,
        second.id: OutboxStatus.PROPOSED,
    }


def test_an_approved_draft_is_never_superseded():
    outbox = [Proposal(id="aaaaaa", kind=DraftKind.BANK_COMPLAINT, to_contact_id=None,
                       subject="Old", body=BODY, status=OutboxStatus.APPROVED)]  # fmt: skip
    _, replaced = propose(outbox, args())
    assert replaced == []
    assert outbox[0].status is OutboxStatus.APPROVED


def test_drafts_are_immutable():
    draft, _ = propose([], args())
    with pytest.raises(ValidationError):
        draft.body = "something else"  # type: ignore[misc]


def test_the_hash_covers_the_recipient_subject_and_body():
    draft, _ = propose([], args())
    changed = [
        draft.model_copy(update={"to_contact_id": "rbi_crpc_email"}),
        draft.model_copy(update={"subject": draft.subject + "!"}),
        draft.model_copy(update={"body": draft.body + " "}),
    ]
    assert len({draft.content_hash, *(c.content_hash for c in changed)}) == 4
    # The status isn't content: approving doesn't change what was approved.
    approved = draft.model_copy(update={"status": OutboxStatus.APPROVED})
    assert approved.content_hash == draft.content_hash


def test_statuses_move_only_along_the_state_machine():
    check_transition(OutboxStatus.PROPOSED, OutboxStatus.APPROVED)
    check_transition(OutboxStatus.APPROVED, OutboxStatus.SENT)
    with pytest.raises(OutboxError, match="a proposed draft can't become sent"):
        check_transition(OutboxStatus.PROPOSED, OutboxStatus.SENT)
    with pytest.raises(OutboxError):
        check_transition(OutboxStatus.REJECTED, OutboxStatus.APPROVED)
    with pytest.raises(OutboxError, match="^an approved draft can't become approved$"):
        check_transition(OutboxStatus.APPROVED, OutboxStatus.APPROVED)
    # Every status has a row, and the end states lead nowhere.
    assert set(TRANSITIONS) == set(OutboxStatus)
    for end in (OutboxStatus.REJECTED, OutboxStatus.SUPERSEDED, OutboxStatus.SENT):
        assert TRANSITIONS[end] == frozenset()


def test_a_draft_is_checked_before_it_is_proposed():
    with pytest.raises(ValidationError):
        Draft(kind="reply_to_bank", subject="Hi", body=BODY)  # subject too short
    with pytest.raises(ValidationError):
        Draft(kind="reply_to_bank", subject="Refund", body="Too short.")
    with pytest.raises(ValidationError):
        Draft(kind="send_money", subject="Refund", body=BODY)
    with pytest.raises(ValidationError):  # no fields beyond the schema, such as a status
        Draft(kind="reply_to_bank", subject="Refund", body=BODY, status="approved")


def test_a_draft_keeps_its_story_outside_the_hash():
    draft, _ = propose([], Draft(kind="reply_to_bank", subject="Refund", body=BODY, story="I x."))
    assert draft.story == "I x."
    # The story is part of the body already; the victim approves the body, not the story.
    assert draft.content_hash == draft.model_copy(update={"story": None}).content_hash


def test_the_mailto_link_carries_the_exact_text():
    body = "Line one & two?\nAmount: ₹40,000 = 100% of the loss #1"
    draft, _ = propose([], args(kind=DraftKind.OMBUDSMAN_COMPLAINT, to="rbi_crpc_email", body=body))
    link = urlsplit(mailto_link(draft))
    assert (link.scheme, unquote(link.path)) == ("mailto", "crpc@rbi.org.in")
    query = parse_qs(link.query)
    # The same text, with line breaks as CRLF, as the mailto standard requires (RFC 6068).
    assert query == {"subject": [draft.subject], "body": [body.replace("\n", "\r\n")]}
    assert "%0D%0A" in link.query


def test_a_bank_draft_link_leaves_the_recipient_empty():
    draft, _ = propose([], args())
    assert mailto_link(draft).startswith("mailto:?subject=")


def test_a_link_can_leave_the_text_out():
    draft, _ = propose([], args(kind=DraftKind.OMBUDSMAN_COMPLAINT, to="rbi_crpc_email"))
    link = mailto_link(draft, with_body=False)
    assert link == "mailto:crpc@rbi.org.in?subject=Unauthorised%20UPI%20debit"
