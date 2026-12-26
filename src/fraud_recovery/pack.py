"""The evidence pack: one PDF of the payments the victim confirmed, to attach to complaints.

A pre-filled email can't carry a file, so the victim attaches this one by hand: to the bank, to
the RBI Ombudsman, and to the police or cybercrime.gov.in when they ask for documents. It holds
only what the victim checked in the app (decision 70):

- a table of the payments they confirmed as the fraud and as money given back, with the bank's
  reference (UTR) for each, and the complaints made so far (dates and numbers);
- the bank's message each payment came from, and only that message: an OTP message pasted with
  it stays out (a bank can read "we sent you an OTP" as the victim's carelessness);
- the screenshots, as the blacked-out copies the app keeps, with the SHA-256 of each original
  file: the fingerprint a court certificate for an electronic record asks for (section 63 of
  the Bharatiya Sakshya Adhiniyam, 2023), should the victim ever need one.

It is a summary made from copies, and says so on every page; the originals on the victim's phone
are the record. It has no [blanks] (a PDF can't be filled in like an email), no name and no full
account number. It is built only when the payments fit the case's facts (ledger.disagreements):
a pack that contradicts the complaint it goes with would hurt the victim.

Every piece of text is put together first and checked like a letter: no secret, and no phone
number, link or email that isn't an official contact, except the exact confirmed references and
receivers. Phone numbers and links inside the quoted messages (a bank's helpline, or a fake
SMS's scam number) are replaced by the output gate's own patterns (safety.redact_contacts).
The text is written as plain text, never as markup. Screenshots are made smaller (JPEG), so the
pack stays under the 5 MB that complaint websites are said to accept for one file.
"""

import io
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from functools import cache
from pathlib import Path

from fontTools.ttLib import TTFont
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image

from fraud_recovery.case import Case
from fraud_recovery.deadlines import BankOutcome, format_day
from fraud_recovery.evidence import Kind, Payment, Recorded, sms_messages
from fraud_recovery.ledger import Entry, Ledger, clock, disagreements, ledger
from fraud_recovery.letters import exact_values
from fraud_recovery.planner import format_inr
from fraud_recovery.regime import IST
from fraud_recovery.safety import CONTACT_MARK, WITHHELD, check_account, redact_contacts
from fraud_recovery.store import Evidence

log = logging.getLogger(__name__)

FONTS = Path(__file__).parent / "fonts"  # DejaVu Sans: free, and it has the ₹ sign
MAX_ATTACHMENT = 5 * 1024 * 1024  # bytes: guides for cybercrime.gov.in say 5 to 10 MB a file
IMAGE_HEIGHT = 1600  # pixels: a phone screenshot stays readable, at a fraction of the size
JPEG_QUALITY = 85
APP = "fraud-recovery-agent"
TITLE = "Evidence of fraudulent transactions"
FOOTER = (
    "Codes, PINs and full account and card numbers were hidden by the app. This is a summary "
    "made from copies: the original messages and screenshots are the record."
)
NOT_SHOWN = "some characters couldn't be shown in the pack and are marked ?"
_OUTCOME = {
    BankOutcome.FULL_REFUND: "a full refund",
    BankOutcome.PARTIAL_REFUND: "a partial refund",
    BankOutcome.REJECTED: "the claim rejected",
}


class CantPack(ValueError):
    """No pack can be made now; the message says why, in the victim's words."""


@dataclass(frozen=True)
class Pack:
    pdf: bytes
    payments: int
    messages: int
    screenshots: int
    notes: tuple[str, ...] = ()  # for the victim: a copy missing, characters not shown


@dataclass
class _Quote:
    label: str  # "Message 1, for payment 2"
    added: str  # "Pasted into the app on 26 Dec 2026"
    text: str


@dataclass
class _Shot:
    number: int
    added: str
    sha256: str
    image: bytes | None  # JPEG; None if the copy is missing
    payments: list[int] = field(default_factory=list)  # the pack's numbers of its payments

    @property
    def label(self) -> str:
        """ "Screenshot 1, for payment 2", "Screenshot 1, for payments 2 and 3"."""
        numbers = [str(n) for n in self.payments]
        if len(numbers) == 1:
            return f"Screenshot {self.number}, for payment {numbers[0]}"
        listed = ", ".join(numbers[:-1]) + f" and {numbers[-1]}"
        return f"Screenshot {self.number}, for payments {listed}"


@dataclass
class _Content:
    """Everything the pack says, as text, before it is drawn."""

    lead: list[str] = field(default_factory=list)
    complaints: list[str] = field(default_factory=list)
    taken: list[tuple[str, ...]] = field(default_factory=list)
    back: list[tuple[str, ...]] = field(default_factory=list)
    totals: list[str] = field(default_factory=list)
    quotes: list[_Quote] = field(default_factory=list)
    removed_contacts: bool = False
    shots: list[_Shot] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def checked_text(self) -> str:
        """All the text the checks must pass: everything but the files' SHA-256 values, which
        are code-made hex (their digit runs can look like a phone or card number)."""
        parts = [*self.lead, *self.complaints, *self.totals]
        parts += [" | ".join(row) for row in (*self.taken, *self.back)]
        for quote in self.quotes:
            parts += [quote.label, quote.added, quote.text]
        parts += [part for shot in self.shots for part in (shot.label, shot.added)]
        return "\n".join(parts)


COLUMNS = ("No.", "Date and time", "Amount", "How", "To or from", "Bank reference", "Source")


def build_pack(case: Case, evidence: Sequence[Evidence], made: datetime) -> Pack:
    """The pack for the case as it is now. Raises CantPack when there is nothing to put in it,
    or when the confirmed payments don't fit the case's facts."""
    found = ledger(case.payments)
    if found is None:
        raise CantPack(
            "there is no confirmed payment yet. Add your bank's SMS with /sms or a screenshot "
            "with /screenshot, and check each payment"
        )
    if problems := disagreements(found, case.letter_facts):  # an unusable payment is one too
        raise CantPack(
            "it would disagree with your case: "
            + "; and ".join(problems)
            + ". Tell the agent what is right, or type /review and the payment's id (like "
            "/review p1) to check a payment again"
        )
    content = _content(case, found, {e.id: e for e in evidence}, made)
    if problems := check_account(content.checked_text(), exact_values(case, found)):
        log.error("evidence pack refused by its own check: %s", problems)
        raise CantPack(
            "a check found something that must not be in it, so it wasn't made. This is a "
            "fault in the app, not something you did"
        )
    entries = len(found.taken) + len(found.back)
    pdf = _draw(content, made)
    return Pack(pdf, entries, len(content.quotes), len(content.shots), tuple(content.notes))


# ------------------------------------------------------------------ what it says


def _content(case: Case, found: Ledger, evidence: dict[str, Evidence], made: datetime) -> _Content:
    content = _Content()
    content.lead = [
        TITLE,
        f"Made on {format_day(made.astimezone(IST).date())} with the {APP} app, from the account "
        "holder's own bank messages and screenshots. The account holder checked each payment "
        "listed here.",
    ]
    content.complaints = _complaints(case)
    numbered = [*found.taken, *found.back]
    number = {entry.id: n for n, entry in enumerate(numbered, start=1)}
    sources = _sources(case.payments, numbered, evidence, content)
    rows = {
        entry.id: _row(number[entry.id], entry, sources.get(entry.id, "")) for entry in numbered
    }
    content.taken = [rows[e.id] for e in found.taken]
    content.back = [rows[e.id] for e in found.back]
    content.totals = _totals(case, found)
    return content


def _complaints(case: Case) -> list[str]:
    known = case.letter_facts
    lines = []
    if reported := known.get("reported_to_bank_on"):
        line = f"Reported to the bank on {format_day(reported)}"
        if number := known.get("bank_complaint_number"):
            line += f", complaint number {number}"
        lines.append(line + ".")
    if ncrp := known.get("reported_to_ncrp_on"):
        lines.append(f"Reported on the 1930 helpline or cybercrime.gov.in on {format_day(ncrp)}.")
    if (replied := known.get("bank_replied_on")) and (outcome := known.get("bank_outcome")):
        lines.append(f"The bank replied on {format_day(replied)}: {_OUTCOME[outcome]}.")
    if filed := known.get("ombudsman_filed_on"):
        lines.append(f"Complaint to the RBI Ombudsman filed on {format_day(filed)}.")
    return lines


def _row(number: int, entry: Entry, source: str) -> tuple[str, ...]:
    payment = entry.payment
    when = format_day(entry.on) + (f", {clock(payment.at)}" if payment.at else "")
    amount = format_inr(entry.amount)
    if payment.kind is Kind.REVERSAL:
        amount += " (reversal or refund)"
    reference = payment.reference or "not in the message"
    if payment.app_id:
        reference += f" (the payment app's own id: {payment.app_id})"
    return (str(number), when, amount, _how(payment), _side(payment), reference, source)


def _how(payment: Payment) -> str:
    if payment.card is not None:
        kind = {True: "credit card", False: "debit card"}.get(payment.credit_card, "card")
        return f"{kind} ending {payment.card}"
    how = str(payment.rail) if payment.rail is not None else "not in the message"
    if payment.account:
        how += f", from account ending {payment.account}"
    return how


def _side(payment: Payment) -> str:
    if payment.other_upi:
        return payment.other_upi
    if payment.other_account:
        return f"account ending {payment.other_account}"
    return "not in the message"


def _totals(case: Case, found: Ledger) -> list[str]:
    lines = []
    if found.taken:
        lines.append(f"Taken by the fraud: {format_inr(found.total_taken)} in {_n(found.taken)}.")
    if found.back:
        lines.append(f"Given back: {format_inr(found.total_back)} in {_n(found.back)}.")
    if found.taken and found.back and found.total_back <= found.total_taken:
        lines.append(f"Not given back yet: {format_inr(found.total_taken - found.total_back)}.")
    lost: Decimal | None = case.letter_facts.get("gross_loss_inr")
    if lost is not None and lost > found.total_taken:
        lines.append(
            f"The complaint states a total loss of {format_inr(lost)}. Only payments with a "
            "message or screenshot in this pack are listed."
        )
    return lines


def _n(entries: tuple[Entry, ...]) -> str:
    return f"{len(entries)} payment{'s' if len(entries) > 1 else ''}"


def _sources(
    records: Sequence[Recorded],
    entries: list[Entry],
    evidence: dict[str, Evidence],
    content: _Content,
) -> dict[str, str]:
    """Where each payment came from ("Message 1", "Screenshot 1"), filling in the quotes and
    the screenshots on the way: only the message each payment was read from, and each
    screenshot once, however many payments it shows."""
    sources: dict[str, str] = {}
    read_from = _messages_read(records, evidence)
    shots: dict[str, int] = {}
    for n, entry in enumerate(entries, start=1):
        item = evidence.get(entry.evidence)
        if item is None:  # pragma: no cover (a payment always has its evidence: foreign key)
            continue
        if item.kind == "sms":
            index = read_from.get(entry.id)
            if index is None:
                content.notes.append(
                    f"the message for payment {n} wasn't found in what you pasted, so it isn't "
                    "quoted"
                )
                continue
            text, removed = _quoted(sms_messages(item.text)[index], entries)
            content.removed_contacts |= removed
            label = f"Message {len(content.quotes) + 1}"
            content.quotes.append(_Quote(f"{label}, for payment {n}", _added(item, "Pasted"), text))
            sources[entry.id] = label
        else:
            if item.id not in shots:
                shots[item.id] = len(content.shots)
                content.shots.append(_shot(item, len(content.shots) + 1, content))
            shot = content.shots[shots[item.id]]
            shot.payments.append(n)
            sources[entry.id] = f"Screenshot {shot.number}"
    return sources


def _messages_read(records: Sequence[Recorded], evidence: dict[str, Evidence]) -> dict[str, int]:
    """The message of its paste each payment was read from, by payment id.

    A paste's payments were read in the order of its messages, at most one from each, and
    numbered in that order (store.add_evidence). So a payment's message is the first one after
    the one before's that has every piece of text the payment's values were read from
    (evidence.ground made sure it has). They are matched in that order, all of them, never only
    the confirmed ones or by date: one message can hold every piece of another ("Rs 2,000 ...
    to fraud@ybl" is all in "Rs 2,000 ... at 10:42 to fraud@ybl, Ref ..."), and the payment
    without a time would take the other's message."""
    read: dict[str, int] = {}
    for item in evidence.values():
        if item.kind != "sms":
            continue
        texts = [" ".join(message.split()) for message in sms_messages(item.text)]
        ours = sorted((r for r in records if r.evidence == item.id), key=_number)
        start = 0
        for record in ours:
            pieces = [" ".join(piece.split()) for piece in record.payment.found.values()]
            for index in range(start, len(texts)):
                if all(piece in texts[index] for piece in pieces):
                    read[record.id] = index
                    start = index + 1
                    break
    return read


def _number(record: Recorded) -> int:
    return int(record.id.lstrip("p") or 0)


def _quoted(message: str, entries: list[Entry]) -> tuple[str, bool]:
    """The message as the pack shows it: contacts that aren't official replaced, except the
    confirmed references and receivers. True if anything was replaced."""
    keep = sorted(
        {v for e in entries for v in (e.payment.reference, e.payment.other_upi) if v},
        key=len,
        reverse=True,
    )
    held = message
    for i, value in enumerate(keep):  # set aside, so the cut can't touch them
        held = held.replace(value, f"\ue000{i}\ue001")
    redacted = redact_contacts(held)
    if redacted.text == WITHHELD:
        return "(The app can't show this message safely; see the original on the phone.)", True
    text = redacted.text
    for i, value in enumerate(keep):
        text = text.replace(f"\ue000{i}\ue001", value)
    return text, CONTACT_MARK in text


def _added(item: Evidence, verb: str) -> str:
    when = datetime.fromisoformat(item.added_at)
    day = when.astimezone(IST).date() if when.tzinfo else when.date()
    return f"{verb} into the app on {format_day(day)}"


def _shot(item: Evidence, number: int, content: _Content) -> _Shot:
    image = None
    if item.image_path and Path(item.image_path).is_file():
        image = _jpeg(Path(item.image_path))
    else:
        content.notes.append(
            f"the app's copy of screenshot {number} is missing, so it isn't in the pack: add the "
            "screenshot again with /screenshot"
        )
    added = (
        f"{_added(item, 'Added')}, from the account holder's own phone. Rows with codes or full "
        "account or card numbers are blacked out."
    )
    return _Shot(number, added, item.sha256, image)


def _jpeg(path: Path) -> bytes:
    """The blacked-out copy, made smaller: at most IMAGE_HEIGHT pixels high, as a JPEG."""
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    if image.height > IMAGE_HEIGHT:
        width = max(1, round(image.width * IMAGE_HEIGHT / image.height))
        image = image.resize((width, IMAGE_HEIGHT), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return out.getvalue()


# ------------------------------------------------------------------ drawing it


@cache
def _glyphs() -> frozenset[int]:
    regular = TTFont(FONTS / "DejaVuSans.ttf").getBestCmap()
    bold = TTFont(FONTS / "DejaVuSans-Bold.ttf").getBestCmap()
    return frozenset(regular) & frozenset(bold)


def shown(text: str) -> tuple[str, bool]:
    """The text with each character the font can't draw replaced by "?"; True if any was."""
    glyphs = _glyphs()
    out = "".join(c if c == "\n" or ord(c) in glyphs else "?" for c in text)
    return out, out != text


class _PDF(FPDF):
    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("DejaVu", size=7)
        self.set_text_color(90)
        self.multi_cell(0, 3.2, f"{FOOTER} Page {self.page_no()} of {{nb}}.", align="C")
        self.set_text_color(0)


def _draw(content: _Content, made: datetime) -> bytes:
    pdf = _PDF(format="A4")
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(True, margin=20)
    pdf.add_font("DejaVu", "", FONTS / "DejaVuSans.ttf")
    pdf.add_font("DejaVu", "B", FONTS / "DejaVuSans-Bold.ttf")
    pdf.set_title(TITLE)
    pdf.set_creator(APP)
    pdf.set_producer(APP)
    pdf.set_lang("en-IN")
    pdf.set_creation_date(made)
    notes = content.notes

    def plain(value: str) -> str:
        drawn, lost = shown(value)
        if lost:
            notes.append(NOT_SHOWN)
        return drawn

    def text(value: str, size: float = 10, bold: bool = False, height: float = 5) -> None:
        pdf.set_font("DejaVu", "B" if bold else "", size)
        pdf.multi_cell(0, height, plain(value), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def heading(value: str) -> None:
        pdf.ln(3)
        text(value, 12, bold=True, height=7)

    def table(rows: list[tuple[str, ...]], side: str) -> None:
        pdf.set_font("DejaVu", size=8)
        widths = (8, 25, 25, 25, 37, 40, 20)
        with pdf.table(col_widths=widths, line_height=4, text_align="LEFT") as drawn:
            head = drawn.row()
            for title in (*COLUMNS[:4], side, *COLUMNS[5:]):
                head.cell(title)
            for row in rows:
                cells = drawn.row()
                for value in row:
                    cells.cell(plain(value))

    pdf.add_page()
    text(content.lead[0], 16, bold=True, height=9)
    text(content.lead[1], 9)
    if content.complaints:
        heading("Complaints made")
        for line in content.complaints:
            text(line)
    if content.taken:
        heading("Payments taken by the fraud")
        table(content.taken, "To")
    if content.back:
        heading("Money given back")
        table(content.back, "From")
    if content.totals:
        pdf.ln(2)
        for line in content.totals:
            text(line, bold=line.startswith(("Taken", "Not given")))
    if content.quotes:
        heading("Messages from the bank")
        text("Each message as the account holder pasted it into the app.", 9)
        if content.removed_contacts:
            text(
                "Phone numbers and links in them, other than the receivers' UPI IDs, were "
                "removed by the app.",
                9,
            )
        for quote in content.quotes:
            pdf.ln(2)
            text(quote.label, bold=True)
            text(quote.added + ":", 9)
            pdf.set_fill_color(242)
            pdf.set_font("DejaVu", size=9)
            pdf.multi_cell(
                0, 4.5, plain(quote.text), fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT
            )
    for shot in content.shots:
        pdf.add_page()
        text(shot.label, 12, bold=True, height=7)
        text(shot.added, 9)
        text(f"SHA-256 fingerprint of the original file: {shot.sha256}", 7, height=4)
        if shot.image is None:
            text("(The app's copy of this screenshot is missing.)", 9)
            continue
        with Image.open(io.BytesIO(shot.image)) as image:
            ratio = image.height / image.width
        room_w, room_h = pdf.epw, pdf.page_break_trigger - pdf.get_y() - 2
        width = min(room_w, room_h / ratio)
        pdf.image(io.BytesIO(shot.image), x=pdf.l_margin + (room_w - width) / 2, w=width)
    content.notes[:] = list(dict.fromkeys(notes))  # each note once
    return bytes(pdf.output())


def size_text(size: int) -> str:
    """1.2 MB, 340 KB."""
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    return f"{max(1, round(size / 1024))} KB"
