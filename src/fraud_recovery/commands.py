"""The victim's side of the outbox: slash commands typed in the chat.

These lines never reach the model. Approving happens here, in plain code: the victim reads the
full draft, types "yes", and the store records the approval of that exact text (its hash). The
model only learns the outcome from the case file on its next call.
"""

import re
import webbrowser
from collections.abc import Callable

from fraud_recovery.case import Case
from fraud_recovery.outbox import (
    DraftKind,
    OutboxError,
    OutboxStatus,
    Proposal,
    check_transition,
    mailto_link,
)
from fraud_recovery.store import CaseStore

HELP = """\
Commands (only the app sees these; the agent never does):
  /outbox        list the drafts the agent has written for you
  /show ID       read a draft in full
  /approve ID    approve a draft after reading it, so you can send it
  /reject ID     say no to a draft; then tell the agent what to change
  /open ID       open an approved draft in your email app, filled in
  /sent ID       note that you sent an approved draft
  /help          this list
  exit           stop (the case is saved)"""

_KIND = {
    DraftKind.BANK_COMPLAINT: "complaint to your bank",
    DraftKind.COMPENSATION_APPLICATION: "compensation application",
    DraftKind.OMBUDSMAN_COMPLAINT: "complaint to the RBI Ombudsman",
    DraftKind.REPLY_TO_BANK: "reply to your bank",
}

_STATUS = {
    OutboxStatus.PROPOSED: "waiting for you",
    OutboxStatus.APPROVED: "approved, not sent yet",
    OutboxStatus.REJECTED: "rejected",
    OutboxStatus.SUPERSEDED: "replaced by a newer draft",
    OutboxStatus.SENT: "sent",
}

BANK_ADDRESS = "your bank (use the complaint address on its official website or app)"

APPROVE_QUESTION = (
    "You send this under your name, so check that every sentence is true.\n"
    "Approve exactly this text? Type yes to approve: "
)

_BLANK = re.compile(r"\[[^\[\]\n]{1,60}\]")


def blanks(text: str) -> list[str]:
    """The [blanks] a draft leaves for the victim, such as their name. We don't collect those."""
    return list(dict.fromkeys(_BLANK.findall(text)))


class OutboxCommands:
    """Handles one slash-command line. Call it with the line the victim typed."""

    def __init__(
        self,
        store: CaseStore,
        case_id: str,
        case: Case,
        ask: Callable[[str], str] = input,
        say: Callable[[str], None] = print,
        open_link: Callable[[str], object] = webbrowser.open,
    ) -> None:
        self.store = store
        self.case_id = case_id
        self.case = case
        self.ask = ask
        self.say = say
        self.open_link = open_link
        self._commands: dict[str, Callable[[str], None]] = {
            "outbox": self.list_drafts,
            "show": self.show,
            "approve": self.approve,
            "reject": self.reject,
            "open": self.open,
            "sent": self.sent,
            "help": lambda _: self.say(HELP),
        }

    def __call__(self, line: str) -> None:
        name, _, argument = line.removeprefix("/").strip().partition(" ")
        command = self._commands.get(name.lower())
        if command is None:
            self.say(f"Unknown command /{name}.\n{HELP}")
            return
        try:
            command(argument.strip())
        except OutboxError as exc:
            self.say(f"Not done: {exc}.")
        finally:
            # The agent reads the outbox from the case, so it must match the database.
            self.case.outbox[:] = self.store.outbox(self.case_id)

    # ------------------------------------------------------------------ commands

    def list_drafts(self, _: str) -> None:
        drafts = self.store.outbox(self.case_id)
        if not drafts:
            self.say("No drafts yet. The agent writes one when you need to send something.")
            return
        for draft in drafts:
            self.say(
                f"  {draft.id}  {_STATUS[draft.status]:<26} {_KIND[draft.kind]}: {draft.subject}"
            )

    def show(self, draft_id: str) -> None:
        for line in draft_lines(self._draft(draft_id)):
            self.say(line)

    def approve(self, draft_id: str) -> None:
        draft = self._draft(draft_id)
        check_transition(draft.status, OutboxStatus.APPROVED)  # before asking, not after
        for line in draft_lines(draft):
            self.say(line)
        answer = self.ask(APPROVE_QUESTION)
        if answer.strip().lower() != "yes":
            self.say("Not approved. Tell the agent what to change, or /approve it later.")
            return
        # The hash of the text shown above: if the stored text differs, the store refuses.
        approved = self.store.decide(
            self.case_id, draft.id, OutboxStatus.APPROVED, approved_hash=draft.content_hash
        )
        self.say("Approved. The app doesn't send anything: you send it yourself.")
        self.say(_how_to_send(approved))

    def reject(self, draft_id: str) -> None:
        draft = self.store.decide(self.case_id, self._draft(draft_id).id, OutboxStatus.REJECTED)
        self.say(f"Rejected {draft.id}. Tell the agent what to change and it will write a new one.")

    def open(self, draft_id: str) -> None:
        draft = self._draft(draft_id)
        if draft.status is not OutboxStatus.APPROVED:
            raise OutboxError(f"draft {draft.id} is {draft.status}; only an approved draft opens")
        self.open_link(mailto_link(draft))
        self.say(
            "Opened your email app. Check the text before you send it; if it is cut short, "
            f"copy it from /show {draft.id}."
        )

    def sent(self, draft_id: str) -> None:
        draft = self.store.decide(self.case_id, self._draft(draft_id).id, OutboxStatus.SENT)
        self.say(f"Noted: you sent {draft.id}. Keep the reply and any reference number.")

    def _draft(self, draft_id: str) -> Proposal:
        if not draft_id:
            raise OutboxError("give the draft's id, as /outbox lists it")
        for draft in self.store.outbox(self.case_id):
            if draft.id == draft_id.lower():
                return draft
        raise OutboxError(f"there is no draft {draft_id!r} in this case; see /outbox")


def draft_lines(draft: Proposal) -> list[str]:
    lines = [
        f"\nDraft {draft.id}: {_KIND[draft.kind]} ({_STATUS[draft.status]})",
        f"To: {draft.to_address or BANK_ADDRESS}",
        f"Subject: {draft.subject}",
        "-" * 60,
        draft.body,
        "-" * 60,
    ]
    if found := blanks(draft.subject + "\n" + draft.body):
        lines.append(f"Fill these in your email app before sending: {', '.join(found)}")
    return lines


def new_draft_lines(before: set[str], case: Case) -> list[str]:
    """A notice for drafts the last turn added, so the victim knows there is one to read."""
    return [
        f"  [new draft {draft.id}: {_KIND[draft.kind]}. Read it with /show {draft.id}, "
        f"approve it with /approve {draft.id}]"
        for draft in case.outbox
        if draft.id not in before and draft.status is OutboxStatus.PROPOSED
    ]


def _how_to_send(draft: Proposal) -> str:
    if draft.to_address is None:
        where = (
            "Send it to your bank: use the complaint email or form on your bank's official "
            "website or app, never an address from a search result or a message you received."
        )
    else:
        where = f"Send it to {draft.to_address}."
    return (
        f"{where} /open {draft.id} opens your email app with it filled in. "
        f"After sending, type /sent {draft.id}."
    )
