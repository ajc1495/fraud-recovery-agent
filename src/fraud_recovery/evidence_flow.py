"""The victim adds their SMS and screenshots: /sms, /screenshot, /evidence and /review; and
/pack makes the evidence pack of the payments they confirmed (pack.py).

No model takes part. Code reads the payments (evidence.py, ocr.py), and the victim decides about
each one, in two steps: was it part of the fraud (or money given back from it), and is every
detail exactly right. Only payments that pass both count, and only then are the case's facts
changed: the amount lost, the dates and the amount given back, with the victim choosing whenever
those differ from what the case already says (they may not have added every payment).

What the victim sees is written by code, so it can't state a wrong rule or a wrong number. The
agent hears about it as the victim's next message, and reads the confirmed payments in the case
file.
"""

import hashlib
import logging
import tempfile
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from fraud_recovery.case import Case, FactsRejected
from fraud_recovery.commands import FACT_LABELS, NO, YES, saved_line
from fraud_recovery.deadlines import format_day
from fraud_recovery.evidence import (
    COMPARABLE,
    COUNTED,
    Kind,
    Payment,
    Rail,
    Recorded,
    Status,
    clean,
    mask_accounts,
    messages,
    read_payments,
    same_payment,
    sms_messages,
    totals,
)
from fraud_recovery.ledger import for_pack, letters_problems, too_many
from fraud_recovery.ocr import OCR, ImageRefused, blacked_out, load_image, rapid_ocr, read_screen
from fraud_recovery.pack import MAX_ATTACHMENT, CantPack, build_pack, size_text
from fraud_recovery.planner import format_inr
from fraud_recovery.regime import IST
from fraud_recovery.store import CaseStore

log = logging.getLogger(__name__)

MAX_PASTE = 20_000  # characters: dozens of SMS. More at once is a mistake, or not SMS.

_STATUS = {
    Status.FOUND: "not checked yet",
    Status.FRAUD: "part of the fraud",
    Status.NOT_FRAUD: "not part of the fraud",
    Status.WRONG: "read wrongly, so not counted",
    Status.BACK: "money given back from the fraud",
    Status.NOT_BACK: "not money back from the fraud",
    Status.NOT_COUNTED: "not counted",
    Status.SAME: "the same payment as {same_as}",
}

FAKE_CREDIT = (
    "Check in your bank's own app or statement that this money really came in: fraudsters send "
    'fake "credited" messages, then ask for the money "back".'
)


class _Stop(Exception):
    """The victim typed something other than an answer: stop asking, and pass it on."""

    def __init__(self, typed: str | None) -> None:
        super().__init__(typed)
        self.typed = typed


class EvidenceCommands:
    """The evidence commands, by name, in `commands` (OutboxCommands dispatches them). Each
    returns what the agent should hear next, if anything (see HowCheck)."""

    def __init__(
        self,
        store: CaseStore,
        case_id: str,
        case: Case,
        ask: Callable[[str], str] = input,
        say: Callable[[str], None] = print,
        ocr: Callable[[], OCR] = rapid_ocr,
        evidence_dir: Path | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(IST),
    ) -> None:
        self.store = store
        self.case_id = case_id
        self.case = case
        self.ask = ask
        self.say = say
        self.ocr = ocr
        if evidence_dir is None:  # next to the database, which already holds the case
            on_disk = store.path != ":memory:"
            base = Path(store.path).parent if on_disk else Path(tempfile.gettempdir())
            evidence_dir = base / "evidence"
        self.evidence_dir = evidence_dir
        self.now = now
        self.commands: dict[str, Callable[[str], str | None]] = {
            "sms": self.sms,
            "screenshot": self.screenshot,
            "evidence": self.list_evidence,
            "review": self.review,
            "pack": self.pack,
        }

    # ------------------------------------------------------------------ adding evidence

    def sms(self, _: str) -> str | None:
        self.say(
            "Paste your bank's SMS about the payments, as they are, with an empty line between "
            "two messages. Then type done on a line by itself.\n"
            "(If an OTP message is among them, its code is removed and never kept.)"
        )
        lines: list[str] = []
        size = 0
        while True:
            try:
                line = self.ask("")
            except EOFError:
                break
            if line.strip().lower() == "done":
                break
            size += len(line) + 1
            if size > MAX_PASTE:
                self.say("That is more than the app reads at once. Paste fewer messages at a time.")
                return None
            lines.append(line)
        text = "\n".join(lines).strip()
        if not text:
            self.say("Nothing was pasted, so nothing was added.")
            return None
        masked = clean(text)
        if masked != mask_accounts(text):
            self.say(
                "I removed a code or a card number from what you pasted. Never share an OTP, PIN "
                "or card number with anyone, even someone who says they are from your bank."
            )
        digest = hashlib.sha256(masked.encode()).hexdigest()
        if self._added_before(digest):
            return None
        payments = read_payments(sms_messages(masked), self.case.today)
        if not payments:
            self.say(_NOTHING_FOUND)
            return None
        evidence, recorded = self.store.add_evidence(self.case_id, "sms", digest, masked, payments)
        self.say(f"Added as {evidence.id}. {_found(payments)}")
        return self._review(recorded)

    def screenshot(self, argument: str) -> str | None:
        if not argument:
            self.say(
                "Give the screenshot's file after the command, like this:\n"
                "  /screenshot C:\\Users\\you\\Pictures\\payment.png\n"
                "(You can drag the file into this window to type its path.)"
            )
            return None
        path = Path(argument.strip().strip("\"'"))
        try:
            image = load_image(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except ImageRefused as exc:
            self.say(f"Not added: {exc}.")
            return None
        except OSError:
            self.say(f"Not added: the file at {path} can't be read.")
            return None
        if self._added_before(digest):
            return None
        typed = self.ask(
            "Is this a screenshot of your own phone's screen (your bank's or payment app, or your "
            "SMS), and not one someone sent you? Type yes or no: "
        ).strip()
        word = typed.lower().strip(" .!")
        if word in NO:
            self.say(
                "Then the app doesn't read payments from it: a screenshot someone sends can be "
                'fake, and a "payment successful" screen is easy to make. Check what really '
                "happened in your own bank's app or SMS. Keep the screenshot, though: it can help "
                "the police. Tell the agent about it."
            )
            return None
        if word not in YES:
            self.say("Not added. Type /screenshot again when you're ready.")
            return typed or None
        self.say("Reading it on this computer: it isn't sent anywhere. This can take a minute.")
        try:
            screen = read_screen(image, self.ocr())
        except Exception:  # the OCR engine is outside our code; a failure mustn't end the chat
            log.exception("reading a screenshot failed")
            self.say(
                "Sorry, the app couldn't read the screenshot. Paste the SMS with /sms instead, or "
                "tell the agent the amount and the date."
            )
            return None
        payments = read_payments(messages(list(screen.texts)), self.case.today)
        if not payments:
            self.say(_NOTHING_FOUND)
            return None
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        copy_path = self.evidence_dir / f"{self.case_id}-{digest[:16]}.png"
        blacked_out(image, screen).save(copy_path, format="PNG")
        evidence, recorded = self.store.add_evidence(
            self.case_id,
            "screenshot",
            digest,
            "\n\n".join(screen.texts),
            payments,
            image_path=str(copy_path),
        )
        self.say(f"Added as {evidence.id}. {_found(payments)}")
        if screen.secret_rows:
            self.say(
                f"The copy the app keeps has {len(screen.secret_rows)} line(s) blacked out (a "
                f"code, or a card or account number): {copy_path}"
            )
        if screen.unclear:
            self.say(
                f"{len(screen.unclear)} line(s) were hard to read, so check the numbers below "
                "with extra care."
            )
        return self._review(recorded)

    def _added_before(self, digest: str) -> bool:
        for evidence in self.store.evidence(self.case_id):
            if evidence.sha256 == digest:
                self.say(f"You added this already, as {evidence.id}. See it with /evidence.")
                return True
        return False

    # ------------------------------------------------------------------ listing and checking

    def list_evidence(self, _: str) -> None:
        added = self.store.evidence(self.case_id)
        if not added:
            self.say(
                "Nothing added yet. Add your bank's SMS with /sms, or a screenshot with "
                "/screenshot."
            )
            return
        payments = self.store.payments(self.case_id)
        for evidence in added:
            day = format_day(datetime.fromisoformat(evidence.added_at).astimezone(IST).date())
            kind = "SMS" if evidence.kind == "sms" else "screenshot"
            self.say(f"  {evidence.id}  {kind}, added {day}")
            if evidence.image_path:
                self.say(f"      copy kept, secrets blacked out: {evidence.image_path}")
            for record in payments:
                if record.evidence == evidence.id:
                    status = _STATUS[record.status].format(same_as=record.same_as)
                    self.say(f"    {record.id}  {summary(record.payment)}: {status}")
        if waiting := [r.id for r in payments if r.status is Status.FOUND]:
            self.say(f"Still to check: {', '.join(waiting)}. Type /review to go through them.")

    def review(self, argument: str) -> str | None:
        payments = self.store.payments(self.case_id)
        if argument:
            picked = [r for r in payments if r.id == argument.strip().lower()]
            if not picked:
                self.say(f"There is no payment {argument!r} in this case; see /evidence.")
                return None
        else:
            picked = [r for r in payments if r.status is Status.FOUND]
            if not picked:
                self.say("No payment is waiting to be checked.")
        return self._review(picked)

    # ------------------------------------------------------------------ the evidence pack

    def pack(self, _: str) -> None:
        self.case.payments[:] = self.store.payments(self.case_id)
        try:
            made = build_pack(self.case, self.store.evidence(self.case_id), self.now())
        except CantPack as exc:
            self.say(f"No evidence pack made: {exc}.")
            return
        path = self.evidence_dir / f"{self.case_id}-evidence-pack.pdf"
        part = path.with_name(path.name + ".part")
        try:  # written whole, then put in place: a failed write never leaves half a pack
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            part.write_bytes(made.pdf)
            part.replace(path)
        except OSError:
            part.unlink(missing_ok=True)
            self.say(
                f"The evidence pack couldn't be saved at {path}. If it is open in another "
                "program, close it, then type /pack again."
            )
            return
        shown = [_count(made.payments, "payment")]
        if made.messages:
            shown.append(_count(made.messages, "message") + " from your bank")
        if made.screenshots:
            shown.append(_count(made.screenshots, "screenshot"))
        self.say(
            f"Evidence pack saved: {path} ({size_text(len(made.pdf))}). It has "
            + _listed(shown)
            + ".\n"
            "Open it and check it before you send it. Then attach it to your complaint to the "
            "bank, to the RBI Ombudsman, and to the police or cybercrime.gov.in when they ask "
            "for documents.\n"
            "Keep the original messages and screenshots on your phone, and don't delete them: "
            "they are the record, and the pack is a copy.\n"
            "If you add or check payments later, type /pack again for a new one."
        )
        if len(made.pdf) > MAX_ATTACHMENT:
            self.say(
                f"It is larger than {size_text(MAX_ATTACHMENT)}, more than some complaint "
                "websites take for one file. If one refuses it, attach the screenshots from your "
                "phone instead, a few at a time."
            )
        for note in made.notes:
            self.say(f"Note: {note}.")

    # ------------------------------------------------------------------ deciding

    def _review(self, records: list[Recorded]) -> str | None:
        """Ask about each payment, then bring the case's facts in line with the counted ones."""
        counted = 0
        previous = evidence_facts(self.store.payments(self.case_id))
        try:
            for record in records:
                counted += self._decide(record) in COUNTED
            saved = self._update_facts(previous)
        except _Stop as stop:
            self.say("I'll stop here. What isn't checked yet waits: type /review to go on.")
            return stop.typed
        except EOFError:
            return None
        finally:
            self.case.payments[:] = self.store.payments(self.case_id)
        if counted and "reported_to_ncrp_on" not in self.case.known:
            self.say(
                "If you haven't reported it yet, call 1930 now, or report it on "
                "cybercrime.gov.in, and give them the payment details above, the bank references "
                "most of all: reporting fast gives the best chance of stopping the money."
            )
        if not (counted or saved):
            return None
        if problems := letters_problems(self.case):
            self.say(
                "Your letters won't list these payments yet, because "
                + "; and ".join(problems)
                + ". Tell the agent what is right, or type /review and the payment's id (like "
                "/review p1) to check a payment again. Until then the letters leave the "
                "transactions for you to fill in."
            )
        elif count := too_many(self.case):
            self.say(
                f"You have confirmed {count} payments, more than a letter can list, so your "
                "letters leave the transactions for you to fill in. Type /pack for a PDF that "
                "lists them all, to attach to your complaints."
            )
        elif for_pack(self.case):
            self.say(
                "Type /pack to make your evidence pack: a PDF of these payments with your bank's "
                "messages, to attach to your complaints."
            )
        return (
            "I added my bank's messages in the app and checked the payments in them. My case is "
            "updated with the ones that were part of the fraud. What should I do now?"
        )

    def _decide(self, record: Recorded) -> Status:
        payment = record.payment
        source = self._source(record)
        self.say(f"\n{record.id}, from your {source}:")
        for line in details(payment):
            self.say(f"  {line}")
        for warning in payment.warnings:
            self.say(f"  Check: {warning}.")
        if (note := _not_counted(payment)) is not None:
            self.say(note)
            return self._set(record, Status.NOT_COUNTED)
        if (same := self._same(record)) is not None:
            return same
        if payment.kind is Kind.DEBIT:
            question = "Was this payment part of the fraud? Type yes or no: "
            yes, no = Status.FRAUD, Status.NOT_FRAUD
        else:
            self.say(FAKE_CREDIT)
            question = (
                "Is this money given back to you from the fraud (a refund, or a reversal of money "
                "taken)? Type yes or no: "
            )
            yes, no = Status.BACK, Status.NOT_BACK
        if not self._yes_no(question):
            return self._set(record, no)
        checked = "the amount, the date" + (" and the reference" if payment.reference else "")
        self.say(f"Check it against your bank's own app or SMS: {checked}, digit by digit.")
        if not self._yes_no("Is every detail above exactly right? Type yes or no: "):
            self.say(
                "Then it isn't counted. Tell the agent the right amount and date in your own words."
            )
            return self._set(record, Status.WRONG)
        return self._set(record, yes)

    def _same(self, record: Recorded) -> Status | None:
        """If the payment repeats one before it (an SMS and a screenshot of one payment), the
        status that says so; None if it is new."""
        payments = self.store.payments(self.case_id)
        earlier = [r for r in payments[: _index(payments, record.id)] if r.status in COMPARABLE]
        for other in earlier:
            same = same_payment(record.payment, other.payment)
            if same is False:
                continue
            if same is True:
                if differs := _differences(record.payment, other.payment):
                    self.say(
                        f"This has the same reference as {other.id}, but {differs}. One of them "
                        f"was read wrongly, so this one isn't counted. Check your bank's "
                        f"statement; if {other.id} is the wrong one, type /review {other.id}."
                    )
                    return self._set(record, Status.NOT_COUNTED)
                self.say(
                    f"This is {other.id} again (the same reference), so it isn't counted twice."
                )
                return self._set(record, Status.SAME, other.id)
            if self._yes_no(
                f"This looks like {other.id}: the same amount, day and other side, and no "
                "reference to tell them apart. Is it the same payment, shown twice? (If the money "
                "was taken twice, say no.) Type yes or no: "
            ):
                return self._set(record, Status.SAME, other.id)
        return None

    def _set(self, record: Recorded, status: Status, same_as: str | None = None) -> Status:
        self.store.decide_payment(self.case_id, record.id, status, same_as)
        return status

    def _yes_no(self, question: str) -> bool:
        typed = self.ask(question).strip()
        word = typed.lower().strip(" .!")
        if word in YES:
            return True
        if word in NO:
            return False
        raise _Stop(typed or None)

    def _source(self, record: Recorded) -> str:
        for evidence in self.store.evidence(self.case_id):
            if evidence.id == record.evidence:
                return "SMS" if evidence.kind == "sms" else "screenshot"
        return "evidence"  # pragma: no cover (a payment always has its evidence)

    # ------------------------------------------------------------------ the case's facts

    def _update_facts(self, previous: dict[str, Any]) -> list[str]:
        """Bring the case's facts in line with the counted payments. A fact the case doesn't
        have is saved. A fact that still says what the payments gave before (`previous`) came
        from them, so it follows them. Any other fact came from elsewhere (the victim's own
        words), so the victim chooses. Returns the names saved."""
        proposed = evidence_facts(self.store.payments(self.case_id))
        update: dict[str, Any] = {}
        forget: list[str] = []
        stale: list[str] = []
        for name in dict.fromkeys([*proposed, *previous]):
            value, current = proposed.get(name), self.case.known.get(name)
            if current == value:
                continue
            from_evidence = current is not None and current == previous.get(name)
            if value is None:  # the payments no longer give it
                if from_evidence and name == "last_transaction_date" and proposed:
                    forget.append(name)  # what is left was taken on one day
                elif from_evidence:
                    stale.append(name)  # never taken away here: the plan needs it
            elif current is None or from_evidence or self._use(name, current, value):
                update[name] = value
        if stale:
            self.say(
                f"Your case still says {', '.join(FACT_LABELS[n] for n in stale)}, which the "
                "payments you confirmed no longer give. If that is wrong now, tell the agent."
            )
        if not (update or forget):
            return []
        before = dict(self.case.known)
        try:
            self.case.record({**update, "forget": forget})
        except FactsRejected as exc:
            self.say(
                f"Not saved in your case: {exc}. Tell the agent, and it will help sort it out."
            )
            return []
        saved = self.store.save_evidence_facts(self.case_id, self.case)
        if line := saved_line(before, self.case):
            self.say(line)
        return saved

    def _use(self, name: str, current: object, value: object) -> bool:
        label = FACT_LABELS[name]
        self.say(
            f"\nYour case says {label}: {_plain(current)}. The payments you confirmed give "
            f"{_plain(value)}.\n"
            f"  1. {_plain(value)}, from the payments you confirmed\n"
            f"  2. {_plain(current)}: keep it (choose this if some of the fraud's payments aren't "
            "added here)"
        )
        typed = self.ask("Type 1 or 2: ").strip()
        picked = typed.strip(" .)")
        if picked == "1":
            return True
        if picked == "2":
            return False
        raise _Stop(typed or None)


def evidence_facts(payments: list[Recorded]) -> dict[str, Any]:
    """The facts the counted payments give: the fraud's first and last day and its total, the
    money given back, and whether a credit card was used (only ever true: a payment by another
    means says nothing about the rest)."""
    fraud = [r.payment for r in payments if r.status is Status.FRAUD]
    back = [r.payment for r in payments if r.status is Status.BACK]
    found = totals(fraud, back)
    if found is None:
        return {}
    facts: dict[str, Any] = {}
    if found.first is not None and found.last is not None:
        facts["transaction_date"] = found.first
        if found.last != found.first:
            facts["last_transaction_date"] = found.last
        facts["gross_loss_inr"] = found.taken
    if back:
        facts["recovered_inr"] = found.back
    if found.credit_card:
        facts["credit_card"] = True
    return facts


_NOTHING_FOUND = (
    "I found no payment in it, so nothing was added. If it shows one, tell the agent the amount "
    "and the date, or try a clearer screenshot of the payment's details."
)


def _found(payments: list[Payment]) -> str:
    codes = sum(p.otp_message for p in payments)
    found = [
        f"{n} {what}{'s' if n != 1 else ''}"
        for n, what in ((len(payments) - codes, "payment"), (codes, "OTP message"))
        if n
    ]
    which = "it" if len(payments) == 1 else "each one"
    return f"Found {' and '.join(found)}. Let's go through {which}."


def _count(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


def _listed(parts: list[str]) -> str:
    """ "a", "a and b", "a, b and c"."""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + f" and {parts[-1]}"


def _index(payments: list[Recorded], payment_id: str) -> int:
    return next(i for i, r in enumerate(payments) if r.id == payment_id)


def _not_counted(payment: Payment) -> str | None:
    """Why a payment can't count, in words for the victim; None if it can."""
    if payment.otp_message:
        return (
            "This is a one-time password (OTP) message, not a payment: its code was removed. "
            "Never share an OTP with anyone, even someone who says they are from your bank."
        )
    if payment.kind is Kind.FAILED:
        return (
            "This payment failed, so it isn't counted as money lost. RBI has separate rules for "
            "failed payments: the bank must put the money back within a set time. If it hasn't "
            "come back, tell the agent, and ask your bank about it."
        )
    if payment.kind is Kind.REQUEST:
        return (
            "This is a request to pay, not a payment: no money moved because of it. Never accept "
            "a request from someone you don't know, and never enter your UPI PIN to receive money."
        )
    unread = [
        what
        for what, value in (
            ("which way the money went", payment.kind),
            ("the amount", payment.amount),
            ("the date", payment.on),
        )
        if value is None
    ]
    if unread:
        return (
            f"I couldn't read {' or '.join(unread)} clearly, so it isn't counted. If it was part "
            "of the fraud, tell the agent the amount and the date."
        )
    return None


def _differences(a: Payment, b: Payment) -> str:
    parts = []
    if a.amount != b.amount:
        parts.append(f"a different amount ({_amount(a)} here, {_amount(b)} there)")
    if a.on != b.on:
        parts.append(f"a different date ({_day(a.on)} here, {_day(b.on)} there)")
    return " and ".join(parts)


# ------------------------------------------------------------------ how a payment is shown

_WHAT = {
    Kind.DEBIT: "{amount} left your account",
    Kind.CREDIT: "{amount} came into your account",
    Kind.REVERSAL: "{amount} given back to your account (a reversal or a refund)",
    Kind.FAILED: "a payment of {amount} that failed",
    Kind.REQUEST: "a request for you to pay {amount}",
}


def details(payment: Payment) -> list[str]:
    """The payment in words, one line per detail, for the victim to check."""
    if payment.otp_message:
        return ["an OTP message (its code was removed)"]
    what = _WHAT.get(payment.kind, "a payment of {amount}") if payment.kind else "{amount}"
    head = what.format(amount=_amount(payment))
    if payment.on is not None:
        head += f", on {format_day(payment.on)}"
        if payment.at is not None:
            head += f" at {payment.at:%I:%M %p}".replace(" 0", " ")
    lines = [head]
    if side := _side(payment):
        lines.append(side)
    if payment.reference is not None:
        grouped = " ".join(
            payment.reference[i : i + 4] for i in range(0, len(payment.reference), 4)
        )
        lines.append(f"bank reference {payment.reference} ({grouped})")
    elif payment.rail is not Rail.CARD and payment.kind in (Kind.DEBIT, Kind.CREDIT, Kind.REVERSAL):
        lines.append(
            "no bank reference in this message: find it in your bank's app or statement (it may "
            "be called UTR or RRN). The bank and 1930 trace the money with it."
        )
    if payment.app_id is not None:
        lines.append(f"the app's own id {payment.app_id} (the bank can't trace with this one)")
    if payment.account is not None:
        lines.append(f"your account ending {payment.account}")
    return lines


def summary(payment: Payment) -> str:
    """One short line, for /evidence."""
    lines = details(payment)
    if payment.reference is not None:
        return f"{lines[0]}, reference {payment.reference}"
    return lines[0]


def _side(payment: Payment) -> str | None:
    rail = f"by {payment.rail}" if payment.rail is not None else ""
    if payment.card is not None:
        kind = {True: "credit card", False: "debit card"}.get(payment.credit_card, "card")
        rail = f"by {kind} ending {payment.card}"
    other = payment.other_upi or (
        f"account ending {payment.other_account}" if payment.other_account else None
    )
    if other is not None:
        incoming = payment.kind in (Kind.CREDIT, Kind.REVERSAL, Kind.REQUEST)
        other = f"{'from' if incoming else 'to'} {other}"
    return " ".join(part for part in (rail, other) if part) or None


def _amount(payment: Payment) -> str:
    return format_inr(payment.amount) if payment.amount is not None else "an amount I couldn't read"


def _day(day: date | None) -> str:
    return format_day(day) if day is not None else "no date"


def _plain(value: object) -> str:
    match value:
        case bool():
            return "yes" if value else "no"
        case date():
            return format_day(value)
        case Decimal():
            return format_inr(value)
    return str(value)
