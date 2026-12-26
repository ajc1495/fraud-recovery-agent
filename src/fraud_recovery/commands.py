"""The victim's side of the app: the outbox commands, and the question about how the money left.

Lines starting with "/" never reach the model. Approving happens here, in plain code: the victim
reads the full draft, types "yes", and the store records the approval of that exact text (its
hash). The model only learns the outcome from the case file on its next call.

`HowCheck` asks the victim to confirm how the money left (why: confirm.py). Nothing can be
approved while that question is open, nor a draft the facts have moved on from, and an
Ombudsman complaint only after the victim has answered the form's two questions about other
proceedings (ombudsman.py).
"""

import tempfile
import webbrowser
from collections.abc import Callable, Mapping
from datetime import date
from decimal import Decimal
from enum import Enum
from pathlib import Path

from fraud_recovery.case import Case
from fraud_recovery.confirm import (
    FACT,
    NOT_SURE,
    STATEMENTS,
    apply_answer,
    follow_up,
    needs_answer,
    says_the_same,
)
from fraud_recovery.deadlines import MoneyLeft, format_day
from fraud_recovery.drafting import stale
from fraud_recovery.ombudsman import FORM_QUESTIONS
from fraud_recovery.outbox import (
    DraftKind,
    OutboxError,
    OutboxStatus,
    Proposal,
    blanks,
    check_transition,
    mailto_link,
)
from fraud_recovery.planner import format_inr
from fraud_recovery.store import CaseStore

HELP = """\
Commands (only the app sees these; the agent never does):
  /outbox        list the drafts the agent has written for you
  /show ID       read a draft in full
  /approve ID    approve a draft after reading it, so you can send it
  /reject ID     say no to a draft; then tell the agent what to change
  /open ID       open an approved draft in your email app, filled in
  /sent ID       note that you sent an approved draft
  /sms           paste your bank's SMS about the payments; the app reads them
  /screenshot F  read a screenshot of a payment (F: its file), on this computer only
  /evidence      list what you added, and the payments found in it
  /review        check the payments found; /review p2 checks p2 again
  /pack          make the evidence pack: a PDF of the payments you checked, for complaints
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


# Longer email links get cut short: Windows passes on about 2,000 characters of one.
MAILTO_LIMIT = 1900

YES = frozenset({"yes", "y", "yeah", "yep", "right", "correct", "haan", "han", "haa", "ha", "ji"})
NO = frozenset({"no", "n", "nope", "wrong", "nahi", "nahin"})


class HowCheck:
    """Asks the victim how the money left, when it has to be confirmed. Call it after a turn.

    Returns what the agent should hear next, or None: the victim's answer when it changed the
    case, or whatever they typed instead of an answer (a worried victim may ask something else;
    that must not get lost). The question then comes back after the next reply.
    """

    def __init__(
        self,
        store: CaseStore,
        case_id: str,
        case: Case,
        ask: Callable[[str], str] = input,
        say: Callable[[str], None] = print,
    ) -> None:
        self.store = store
        self.case_id = case_id
        self.case = case
        self.ask = ask
        self.say = say

    def __call__(self, for_letter: bool = False) -> str | None:
        if not needs_answer(self.case, for_letter):
            return None
        try:
            return self._check()
        except EOFError:  # input ended: still open, so it is asked next time
            return None

    def _check(self) -> str | None:
        suggested: MoneyLeft | None = self.case.known.get(FACT)
        self.say("\nOne thing to check, because your rights and your letter depend on it.")
        if suggested is not None:
            self.say(f'I understood: "{STATEMENTS[suggested]}"')
            typed = self.ask("Is that right? Type yes or no: ").strip()
            word = typed.lower().strip(" .!")
            if word in YES:
                return self._save(suggested)
            if word not in NO:
                return self._later(typed)
        self.say("How did the money leave your account?")
        options = [*STATEMENTS.items(), (None, NOT_SURE)]
        for number, (_, text) in enumerate(options, start=1):
            self.say(f"  {number}. {text}")
        typed = self.ask(f"Type a number from 1 to {len(options)}: ").strip()
        picked = typed.strip(" .)")
        if not (picked.isascii() and picked.isdigit() and 1 <= int(picked) <= len(options)):
            return self._later(typed)
        return self._save(options[int(picked) - 1][0])

    def _later(self, typed: str) -> str | None:
        self.say("I'll ask again later. Until then, no letter says how the money left.")
        return typed or None

    def _save(self, how: MoneyLeft | None) -> str | None:
        before = {draft.id for draft in self.case.outbox}
        answer = apply_answer(self.case, how)
        self.store.save_answer(self.case_id, self.case, answer)
        self.say(
            "Thank you. No letter will say how the money left." if how is None else "Thank you."
        )
        if answer.letter is not None:
            self.say("Your letter to the bank is updated with this.")
        if answer.rewritten:
            self.say("Your other waiting letters are updated with this too.")
        for line in new_draft_lines(before, self.case):
            self.say(line)
        if answer.withdrawn:
            self.say(
                f"  [withdrawn, because it may say this wrongly: {', '.join(answer.withdrawn)}]"
            )
        for draft in self.case.outbox:
            if (
                draft.kind is DraftKind.BANK_COMPLAINT
                and draft.status is OutboxStatus.APPROVED
                and not says_the_same(self.case, draft)
            ):
                self.say(
                    f"  [the letter you approved earlier ({draft.id}) doesn't have this: ask for "
                    "a new one before you send it]"
                )
        return follow_up(answer)


class OutboxCommands:
    """Handles one slash-command line. Call it with the line the victim typed. Returns what the
    agent should hear next, if the command led to that (see HowCheck)."""

    def __init__(
        self,
        store: CaseStore,
        case_id: str,
        case: Case,
        ask: Callable[[str], str] = input,
        say: Callable[[str], None] = print,
        open_link: Callable[[str], object] = webbrowser.open,
        letters_dir: Path | None = None,
        more: Mapping[str, Callable[[str], str | None]] | None = None,
    ) -> None:
        self.store = store
        self.case_id = case_id
        self.case = case
        self.ask = ask
        self.say = say
        self.open_link = open_link
        if letters_dir is None:  # next to the database, which already holds the case
            on_disk = store.path != ":memory:"
            base = Path(store.path).parent if on_disk else Path(tempfile.gettempdir())
            letters_dir = base / "letters"
        self.letters_dir = letters_dir
        self.check_how = HowCheck(store, case_id, case, ask, say)
        self._commands: dict[str, Callable[[str], str | None]] = {
            "outbox": self.list_drafts,
            "show": self.show,
            "approve": self.approve,
            "reject": self.reject,
            "open": self.open,
            "sent": self.sent,
            "help": lambda _: self.say(HELP),
            **(more or {}),  # the evidence commands (evidence_flow.py)
        }

    def __call__(self, line: str) -> str | None:
        name, _, argument = line.removeprefix("/").strip().partition(" ")
        command = self._commands.get(name.lower())
        if command is None:
            self.say(f"Unknown command /{name}.\n{HELP}")
            return None
        try:
            return command(argument.strip())
        except OutboxError as exc:
            self.say(f"Not done: {exc}.")
            return None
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

    def approve(self, draft_id: str) -> str | None:
        draft = self._draft(draft_id)
        check_transition(draft.status, OutboxStatus.APPROVED)  # before asking, not after
        message = None
        for_letter = draft.kind is DraftKind.BANK_COMPLAINT
        if needs_answer(self.case, for_letter):  # a letter must not go out while this is open
            message = self.check_how(for_letter)
            if needs_answer(self.case, for_letter):
                self.say("Not approved: your answer to that comes first.")
                return message
            draft = self._draft(draft_id)
            if draft.status is not OutboxStatus.PROPOSED:
                self.say(f"Draft {draft.id} no longer fits your answer. Read the new one first.")
                return message
        if stale(self.case, draft):
            self.say(
                f"Not approved: draft {draft.id} was written before your case changed, so it may "
                "be wrong now. Ask the agent to write it again."
            )
            return message
        if draft.kind is DraftKind.OMBUDSMAN_COMPLAINT:
            stop = self._form_questions(draft)
            if stop is not None:
                return stop
        for line in draft_lines(draft):
            self.say(line)
        answer = self.ask(APPROVE_QUESTION)
        if answer.strip().lower() != "yes":
            self.say("Not approved. Tell the agent what to change, or /approve it later.")
            return message
        # The hash of the text shown above: if the stored text differs, the store refuses.
        approved = self.store.decide(
            self.case_id, draft.id, OutboxStatus.APPROVED, approved_hash=draft.content_hash
        )
        self.say("Approved. The app doesn't send anything: you send it yourself.")
        self.say(_how_to_send(approved))
        return message

    def _form_questions(self, draft: Proposal) -> str | None:
        """The Ombudsman form's questions only the victim can answer. The form says No to both,
        so a Yes rejects the draft, and the agent hears why. None: both were No."""
        self.say("\nTwo questions from RBI's complaint form, which only you can answer.")
        for question, reason in FORM_QUESTIONS:
            self.say(question)
            typed = self.ask("Type yes or no: ").strip()
            word = typed.lower().strip(" .!")
            if word in NO:
                continue
            if word not in YES:
                self.say("Not approved: answer yes or no first. You can /approve it again later.")
                return typed or None
            self.store.decide(self.case_id, draft.id, OutboxStatus.REJECTED)
            self.say(
                "Then the Ombudsman can't take this complaint, so I didn't approve it. "
                "The agent will help you with what you can do instead."
            )
            return (
                f"I told the app that {reason}, so it didn't approve the Ombudsman complaint. "
                "What can I do now?"
            )
        return None

    def reject(self, draft_id: str) -> None:
        draft = self.store.decide(self.case_id, self._draft(draft_id).id, OutboxStatus.REJECTED)
        self.say(f"Rejected {draft.id}. Tell the agent what to change and it will write a new one.")

    def open(self, draft_id: str) -> None:
        draft = self._draft(draft_id)
        if draft.status is not OutboxStatus.APPROVED:
            raise OutboxError(f"draft {draft.id} is {draft.status}; only an approved draft opens")
        link = mailto_link(draft)
        if len(link) <= MAILTO_LIMIT:
            self.open_link(link)
            self.say("Opened your email app. Check the text before you send it.")
            return
        # Too long to go through the link whole: the address and subject go, the text is saved.
        self.letters_dir.mkdir(parents=True, exist_ok=True)
        path = self.letters_dir / f"{self.case_id}-{draft.id}.txt"
        to = draft.to_address or BANK_ADDRESS
        path.write_text(f"To: {to}\nSubject: {draft.subject}\n\n{draft.body}\n", encoding="utf-8")
        self.open_link(mailto_link(draft, with_body=False))
        self.say(
            "This letter is too long for your email app to fill in by itself, so it opened with "
            f"only the address and subject. Copy the text into the email from /show {draft.id}, "
            f"or from this file: {path}"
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
    if len(mailto_link(draft)) <= MAILTO_LIMIT:
        opens = f"/open {draft.id} opens your email app with it filled in."
    else:
        opens = (
            f"/open {draft.id} opens your email app with the address and subject; the text is "
            "too long to go with them, so the app saves it for you to copy in."
        )
    return f"{where} {opens} After sending, type /sent {draft.id}."


# The facts in the victim's words, for the line that shows what was really saved.
FACT_LABELS = {
    "transaction_date": "date of the fraud",
    "last_transaction_date": "last day of the fraud",
    "gross_loss_inr": "amount lost",
    "recovered_inr": "amount you got back",
    "cross_border": "paid to someone abroad",
    "credit_card": "by credit card",
    "victim_is_individual": "an individual's account",
    "compensation_claimed_before": "claimed RBI's compensation before",
    "reported_to_bank_on": "reported to the bank on",
    "bank_complaint_number": "the bank's complaint number",
    "reported_to_ncrp_on": "reported to 1930 or cybercrime.gov.in on",
    "compensation_applied_on": "applied for compensation on",
    "compensation_received_on": "compensation received on",
    "bank_replied_on": "the bank replied on",
    "bank_outcome": "the bank's answer",
    "ombudsman_filed_on": "complained to the Ombudsman on",
}


def saved_line(before: Mapping[str, object], case: Case) -> str | None:
    """What the last turn really saved. Seen live: "your updates have been recorded", with
    nothing saved. How the money left isn't here, because HowCheck asks about it."""
    saved = [
        f"{label}: {_plain(case.known[name])}"
        for name, label in FACT_LABELS.items()
        if name in case.known and case.known[name] != before.get(name)
    ]
    removed = [FACT_LABELS[n] for n in before if n in FACT_LABELS and n not in case.known]
    parts = []
    if saved:
        parts.append(f"saved in your case: {'; '.join(saved)}")
    if removed:
        parts.append(f"removed: {', '.join(removed)}")
    return f"  [{'. '.join(parts)}]" if parts else None


def _plain(value: object) -> str:
    match value:
        case bool():
            return "yes" if value else "no"
        case date():
            return format_day(value)
        case Decimal():
            return format_inr(value)
        case Enum():
            return str(value.value).replace("_", " ")
    return str(value)
