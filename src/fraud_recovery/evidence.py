"""Payments read from the victim's SMS and screenshots: candidates, never facts.

Evidence arrives as text: an SMS the victim pastes, or a screenshot that `ocr.py` turns into text.
This module finds the payments in that text with plain rules. Nothing here is a fact: the victim
ticks which payments were the fraud and confirms the digits (`evidence_flow.py`), and only then
do the case's facts change.

The rules come from a check of what can cost a victim money (STUDY_NOTES, Q44):
- One wrong digit in a reference (the UTR the bank and 1930 trace the money with) and the money
  can't be traced, and a reference has no check digit. So a value is taken only from a labelled
  place, exactly as written, and must appear in the message (`ground`). A reference with letters
  among its digits ("61234S678901": OCR misread a 5) or of the wrong length is reported, never
  "fixed".
- A wrong value is worse than a missing one. Where a message has two amounts, two dates, two
  references or two accounts that could be the payment's, none is chosen and the victim is asked.
- Kinds stay apart: money that left (a debit), money that came in (a credit: fake "credited"
  messages are a common trick), money given back (a reversal or refund, which lowers the loss),
  a failed payment (RBI's rules on failed payments, not the fraud rules) and a request to pay
  (no money moved by itself). An OTP message isn't a payment.
- Balances are never read: they aren't needed, and they are private.
- Dates are written day first in India: 01-02-27 is 1 Feb 2027.
"""

import re
from dataclasses import dataclass
from datetime import date, time
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from fraud_recovery.safety import SECRET_MARK, mask_secrets


class Kind(StrEnum):
    DEBIT = "debit"  # money left the victim's account
    CREDIT = "credit"  # money came in
    REVERSAL = "reversal"  # money given back: a reversal or a refund
    FAILED = "failed"  # a payment that failed
    REQUEST = "request"  # a request to pay (a UPI collect request): no money moved by itself


class Rail(StrEnum):
    UPI = "UPI"
    IMPS = "IMPS"
    NEFT = "NEFT"
    RTGS = "RTGS"
    CARD = "card"


class Payment(BaseModel):
    """One payment as a message shows it. Every value is None unless the message gives it
    plainly; `found` keeps the exact text each value was read from."""

    model_config = ConfigDict(frozen=True)

    kind: Kind | None = None
    amount: Decimal | None = None
    on: date | None = None
    at: time | None = None
    rail: Rail | None = None
    # The bank's reference: a 12-digit UPI or IMPS reference (RRN, often called the UTR), or the
    # longer UTR of an NEFT or RTGS transfer. This is what the bank and 1930 trace money with.
    reference: str | None = None
    app_id: str | None = None  # a payment app's own id: the bank can't trace with it
    account: str | None = None  # the last digits of the victim's account, as the message shows
    card: str | None = None  # the last 4 digits of the card
    credit_card: bool | None = None
    other_upi: str | None = None  # the UPI ID of the other side (who got or sent the money)
    other_account: str | None = None  # the last digits of the other side's account
    otp_message: bool = False  # a one-time password message (its code was masked), not a payment
    found: dict[str, str] = Field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return self.kind is None and self.amount is None and self.reference is None


# ------------------------------------------------------------------ the patterns

_CURRENCY = r"(?:₹|\bRs\.?|\bINR)"
_NUMBER = r"\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?"
# Not followed by more of a number, nor by a word that multiplies it ("Rs 1.5 lakh" isn't ₹1.50).
_END = r"(?![\d,]|\.\d|\s*(?:lakhs?|lacs?|crores?|thousand)\b)"
_AMOUNT = re.compile(rf"{_CURRENCY}\s*(?P<n>{_NUMBER}){_END}", re.IGNORECASE)
# SBI writes "debited by 500.0", with no currency.
_BARE_AMOUNT = re.compile(
    rf"\b(?:debited|credited)\s+(?:by|for|with)\s+(?P<n>{_NUMBER}){_END}", re.IGNORECASE
)
_BALANCE_BEFORE = re.compile(
    r"(?:bal(?:ance)?|avl|avail(?:able)?|limit|lmt)\b[^\d₹]{0,12}$", re.IGNORECASE
)
# "Rs 1.5 lakh": not read as an amount (see _END), but the victim is told why it was left out.
_IN_WORDS = re.compile(
    rf"{_CURRENCY}\s*(?:{_NUMBER})\s*(?:lakhs?|lacs?|crores?|thousand)\b", re.IGNORECASE
)
_FOREIGN = re.compile(r"\b(?:USD|EUR|GBP|AED|SGD|AUD|CAD|JPY|CNY|CHF)\s?\d", re.IGNORECASE)

_FAILED = re.compile(
    r"\b(?:failed|declined|unsuccessful|could not be (?:processed|completed))\b", re.IGNORECASE
)
# A request to pay. Checked before money in: "You have received a payment request of Rs 2,500"
# is a request, not a credit (the check set found that one).
_REQUEST = re.compile(
    r"\b(?:has requested|is requesting|requested (?:money|payment|rs|inr|₹)|"
    r"(?:collect|payment|money|upi) request|"
    r"request(?:ing)? (?:money|payment|for rs|for inr|for ₹))",
    re.IGNORECASE,
)
_GIVEN_BACK = re.compile(r"\b(?:revers(?:al|ed)|refund(?:ed)?|chargeback)\b", re.IGNORECASE)
# Money given back into an account, said without "credited": "reversed to your A/c". It wins over
# "failed": "reversed to your A/c ... for failed UPI txn" is money that came back. Not a promise:
# "will be reversed to your account" is money that hasn't come back yet.
_NOT_YET = r"(?<!will be )(?<!shall be )(?<!would be )(?<!to be )(?<!may be )(?<!will get )"
_BACK_IN = re.compile(rf"\b{_NOT_YET}(?:reversed|refunded)\s+(?:to|in(?:to)?)\b", re.I)
_DEBIT = re.compile(
    r"\b(?:debited|debit of|spent|sent|paid|withdrawn|deducted|transferred|trf to|"
    r"dr\.?\s*(?:from|to)|payment (?:of|successful|done))\b",
    re.IGNORECASE,
)
_CREDIT = re.compile(
    r"\b(?:credited|received|deposited|cr\.?\s*(?:to|in)\s+(?:your|a/?c|acct?))\b", re.IGNORECASE
)
_OTP = re.compile(r"\b(?:otp|one[- ]time password)\b", re.IGNORECASE)
# Only these make a message that names an OTP a payment ("debited ... never share your OTP").
# "OTP sent for a txn of Rs 500" is not one: "sent" is a debit word only in receipts.
_MOVED = re.compile(r"\b(?:debited|spent|withdrawn|deducted|credited|dr\.?\s*from)\b", re.I)

# The bank's reference, after a label: "UPI Ref No 612345678901", "Refno 612345678901", "RRN",
# "UTR: ...", "UPI transaction ID", "IMPS Ref no". A bare "Transaction ID" is left out on
# purpose: apps label their own ids that way.
_REF_LABEL = re.compile(
    r"\b(?:UPI\s*(?:Ref(?:erence)?|txn|transaction)?\s*(?:No\.?|number|ID)?"
    r"|IMPS\s*Ref(?:erence)?\s*(?:No\.?|number)?"
    r"|Ref(?:erence)?\s*(?:No\.?|number|ID)?|RRN(?:\s*No\.?)?|UTR(?:\s*No\.?)?"
    r"|Txn\s*Ref(?:\s*No\.?)?)"
    r"\s*[:.#\-]?\s*\(?(?P<token>[A-Za-z0-9]{6,24})\b",
    re.IGNORECASE,
)
# In a statement-style narration: "UPI/P2A/612345678901/RAMESH", "IMPS/612345678901/".
_REF_NARRATION = re.compile(r"\b(?:UPI|IMPS)/(?:[A-Z0-9]{2,5}/)?(?P<token>\d{12})(?=/|\b)")
_NEFT_NARRATION = re.compile(r"\b(?:NEFT|RTGS)[/-](?P<token>[A-Z]{4}[A-Z0-9]{12,18})\b")
_NEFT_UTR = re.compile(r"[A-Z]{4}[A-Z0-9]{12,18}")
_LOOKALIKE = re.compile(r"[0-9OoIlSsBZ]{12}")  # 12 digits, some of them misread as letters
_UNLABELLED_12 = re.compile(r"\b(?:transaction|txn)\s*id\s*[:#]?\s*(?P<token>\d{12})\b", re.I)
_APP_ID = re.compile(
    r"\b(?:transaction|txn|order)\s*id\s*[:#]?\s*(?P<id>(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{10,40})\b",
    re.IGNORECASE,
)

_MONTHS = {m: n for n, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_MON = r"(?P<mon>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_CLOCK = r"(?:[: T](?P<h>\d{2}):(?P<mi>\d{2})(?::(?P<s>\d{2}))?)?"
_DATES = (
    # 2026-12-26, 2026-12-26:14:32:05 (HDFC's cards), 2026:12:26 (Bank of Baroda)
    re.compile(rf"(?<!\d)(?P<y>20\d\d)[-:/.](?P<m>\d{{1,2}})[-:/.](?P<d>\d{{1,2}})(?!\d){_CLOCK}"),
    # 26-12-26, 26/12/2026, 26.12.26: day first
    re.compile(r"(?<![\d.])(?P<d>\d{1,2})[-/.](?P<m>\d{1,2})[-/.](?P<y>\d{4}|\d{2})(?![\d.]\d)"),
    # 26Dec26, 26-Dec-26, 26 Dec 2026, 26 December 2026
    re.compile(rf"(?<!\d)(?P<d>\d{{1,2}})[- ]?{_MON}[- ,]*(?P<y>\d{{4}}|\d{{2}})(?!\d)", re.I),
    # Dec 26, 2026
    re.compile(rf"\b{_MON} (?P<d>\d{{1,2}}),? (?P<y>\d{{4}})(?!\d)", re.IGNORECASE),
)
_TIME = re.compile(
    r"(?<![\d:])(?P<h>[01]?\d|2[0-3]):(?P<mi>[0-5]\d)(?::(?P<s>[0-5]\d))?"
    r"(?:\s*(?P<ap>[ap])\.?m\b\.?)?(?![\d:])",
    re.IGNORECASE,
)

# "A/c XX1234", "A/cX1234", "Acct XX234", "AC X1234", "a/c no. **1234": masked, last digits shown.
_ACCOUNT_WORD = r"(?<![a-z])(?:a/c|acct|account|ac)(?:\s*(?:no\.?|number))?\.?\s*[:\-]?\s*"
_ACCOUNT = re.compile(rf"{_ACCOUNT_WORD}(?P<mask>[x*•]{{1,12}})\s?(?P<last>\d{{3,6}})(?!\d)", re.I)
# An account number written out in full: kept only as its last 4 digits (`mask_accounts`).
_FULL_ACCOUNT = re.compile(rf"{_ACCOUNT_WORD}(?P<digits>\d(?:[ -]?\d){{8,17}})(?!\d)", re.I)
# The word before an account says whose it is ("to A/c XX5678", "from A/c XX1234"); "to your
# account" is the victim's own. After "beneficiary" or "payee", a little further back, it is the
# other side's ("to beneficiary RAJ ENTERPRISES A/c XXXX5544").
_SIDE_BEFORE = re.compile(r"\b(?P<word>to|from|by)\b(?!\s+(?:your|ur)\b)[^.;]{0,8}$", re.I)
_PAYEE_BEFORE = re.compile(r"\b(?:beneficiary|payee)\b[^.;]{0,30}$", re.IGNORECASE)
_CARD = re.compile(
    r"(?<![a-z])card\b(?:\s*(?:no\.?|number))?[^.\n\d]{0,20}?"
    r"(?:ending\s*(?:with|in)?\s*|[x*•]+\s?)(?P<last>\d{4})(?!\d)",
    re.IGNORECASE,
)
# A UPI ID's handle has no dot (that would be an email), but one may end a sentence.
_UPI_ID = re.compile(
    r"(?<![\w.\-@])(?P<vpa>[A-Za-z0-9][\w.\-]{1,254}@[A-Za-z][A-Za-z0-9]{1,63})(?![\w\-@]|\.\w)"
)
_DIRECTION = re.compile(r"\b(?:to|from|by)\b", re.IGNORECASE)
_RAILS = re.compile(r"\b(?:UPI|IMPS|NEFT|RTGS)\b|(?<![a-z])card\b", re.IGNORECASE)


# ------------------------------------------------------------------ reading a message


def messages(parts: list[str]) -> list[str]:
    """Parts of text (lines, or a screenshot's blocks) joined into messages. A part with an
    amount starts a new message when the message so far already has one; any other part belongs
    to the message before it (a receipt's reference sits below its amount)."""
    found: list[str] = []
    current: list[str] = []
    for part in parts:
        if not part.strip():
            continue
        if current and _amounts(part) and _amounts(" ".join(current)):
            found.append("\n".join(current))
            current = []
        current.append(part)
    if current:
        found.append("\n".join(current))
    return found


def sms_messages(text: str) -> list[str]:
    """Pasted SMS: a blank line always ends a message; within a block, lines join as above."""
    return [m for block in re.split(r"\n\s*\n", text) for m in messages(block.splitlines())]


def read_payments(found_messages: list[str], today: date) -> list[Payment]:
    """The payment in each message; messages with none are left out."""
    payments = []
    for message in found_messages:
        payment = read_message(message, today)
        if not payment.is_empty or payment.otp_message:
            payments.append(payment)
    return payments


def read_message(message: str, today: date) -> Payment:
    """The payment one message describes, with a warning for each value that was unclear."""
    flat = " ".join(message.split())
    found: dict[str, str] = {}
    warnings: list[str] = []
    if SECRET_MARK in flat or (_OTP.search(flat) and not _MOVED.search(flat)):
        return Payment(otp_message=True)

    kind = _kind(flat)
    amount = _one_amount(flat, found, warnings)
    if _FOREIGN.search(flat):
        warnings.append("an amount isn't in rupees: tell the agent about this payment")
    if words := _IN_WORDS.search(flat):
        warnings.append(f'"{words.group()}" is written partly in words, so it wasn\'t read')
    on, at = _one_date(flat, today, found, warnings)
    reference, rail_from_ref = _one_reference(flat, found, warnings)
    account, other_account = _accounts(flat, kind, found, warnings)
    card = _one(_CARD, flat, "last", "card", found)
    lower = flat.lower()
    credit_card = True if "credit card" in lower else False if "debit card" in lower else None
    payment = Payment(
        kind=kind,
        amount=amount,
        on=on,
        at=at,
        rail=rail_from_ref or _rail(flat, card),
        reference=reference,
        app_id=_one(_APP_ID, flat, "id", "app_id", found),
        account=account,
        card=card,
        credit_card=credit_card if card is not None or credit_card else None,
        other_upi=_other_upi(flat, kind, found, warnings),
        other_account=other_account,
        found=found,
        warnings=tuple(warnings),
    )
    return ground(payment, message)


def ground(payment: Payment, message: str) -> Payment:
    """The payment with only the values whose text is in the message. Holds by construction for
    the rules above; it is checked anyway, so no later reader (an OCR fix, a model) can add a
    value the victim's own text doesn't have."""
    flat = " ".join(message.split())
    missing = [name for name, text in payment.found.items() if " ".join(text.split()) not in flat]
    if not missing:
        return payment
    cleared = dict.fromkeys(missing)
    return payment.model_copy(
        update={
            **cleared,
            "found": {n: t for n, t in payment.found.items() if n not in missing},
            "warnings": (
                *payment.warnings,
                f"not in the message, so dropped: {', '.join(missing)}",
            ),
        }
    )


def clean(text: str) -> str:
    """Text from the victim's evidence, safe to keep and read: full account numbers cut to their
    last 4 digits, then OTPs, PINs and card numbers masked. In that order: a 14-digit account
    number can pass the card-number check by chance, and was once masked as a "card", which made
    a UPI payment look like a card payment."""
    return mask_secrets(mask_accounts(text)).text


def mask_accounts(text: str) -> str:
    """Account numbers written in full, cut to their last 4 digits ("A/c 1234567890" ->
    "A/c XX7890"): the case needs no more, and less is safer to keep."""

    def shorten(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group("digits"))
        start = match.start("digits") - match.start()
        return f"{match.group()[:start]}XX{digits[-4:]}"

    return _FULL_ACCOUNT.sub(shorten, text)


# ------------------------------------------------------------------ the pieces


def _kind(text: str) -> Kind | None:
    if _BACK_IN.search(text):
        return Kind.REVERSAL
    if _FAILED.search(text):
        return Kind.FAILED
    if _REQUEST.search(text):
        return Kind.REQUEST
    debit, credit = _DEBIT.search(text), _CREDIT.search(text)
    if credit and _GIVEN_BACK.search(text) and (debit is None or credit.start() < debit.start()):
        return Kind.REVERSAL
    if debit and credit:  # "A/c XX234 debited ...; RAMESH credited": the first one is ours
        return Kind.DEBIT if debit.start() < credit.start() else Kind.CREDIT
    if debit:
        return Kind.DEBIT
    if credit:
        return Kind.CREDIT
    return None


def _amounts(text: str) -> list[re.Match[str]]:
    """The amounts that could be the payment's: not a balance or a credit limit."""
    matches = [*_AMOUNT.finditer(text), *_BARE_AMOUNT.finditer(text)]
    return [
        m for m in matches if not _BALANCE_BEFORE.search(text[max(0, m.start() - 25) : m.start()])
    ]


def _one_amount(text: str, found: dict[str, str], warnings: list[str]) -> Decimal | None:
    values: dict[Decimal, str] = {}
    for match in _amounts(text):
        try:
            value = Decimal(match.group("n").replace(",", ""))
        except InvalidOperation:  # pragma: no cover (the pattern only matches numbers)
            continue
        if value > 0:
            values.setdefault(value, match.group())
    if len(values) > 1:
        shown = ", ".join(values.values())
        warnings.append(f"more than one amount ({shown}): check which one is the payment")
        return None
    if not values:
        return None
    ((value, text_found),) = values.items()
    found["amount"] = text_found
    return value


def _one_date(
    text: str, today: date, found: dict[str, str], warnings: list[str]
) -> tuple[date | None, time | None]:
    days: dict[date, re.Match[str]] = {}
    taken: list[tuple[int, int]] = []  # spans already read, so "26 Dec 2026" isn't read twice
    for pattern in _DATES:
        for match in pattern.finditer(text):
            if any(start < match.end() and match.start() < end for start, end in taken):
                continue
            day = _as_date(match)
            if day is not None:
                days.setdefault(day, match)
                taken.append(match.span())
    if len(days) > 1:
        shown = ", ".join(f"{d.day} {d:%b %Y}" for d in sorted(days))
        warnings.append(f"more than one date ({shown}): check which day the payment was")
        return None, None
    if not days:
        return None, None
    ((day, match),) = days.items()
    if day > today:
        warnings.append(f"the date {day.day} {day:%b %Y} is after today: check it")
        return None, None
    found["on"] = match.group()
    return day, _clock(match, text)


def _as_date(match: re.Match[str]) -> date | None:
    parts = match.groupdict()
    year = int(parts["y"])
    year += 2000 if year < 100 else 0
    month = _MONTHS[parts["mon"][:3].lower()] if parts.get("mon") else int(parts["m"])
    try:
        return date(year, month, int(parts["d"]))
    except ValueError:
        return None


def _clock(match: re.Match[str], text: str) -> time | None:
    """The time of day: written with the date (HDFC's "2026-12-26:14:32:05"), or the one time
    elsewhere in the message. Shown to the victim; nothing is decided by it."""
    if match.groupdict().get("h"):
        return _as_time(match.group("h"), match.group("mi"), match.group("s"), None)
    times = {t for m in _TIME.finditer(text) if (t := _as_time(m["h"], m["mi"], m["s"], m["ap"]))}
    return times.pop() if len(times) == 1 else None


def _as_time(hour: str, minute: str, second: str | None, half: str | None) -> time | None:
    h = int(hour)
    if half is not None:
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if half.lower() == "p" else 0)
    try:
        return time(h, int(minute), int(second or 0))
    except ValueError:
        return None


def _one_reference(
    text: str, found: dict[str, str], warnings: list[str]
) -> tuple[str | None, Rail | None]:
    references: dict[str, tuple[str, Rail | None]] = {}  # reference -> (its text, its rail)
    for match in _REF_LABEL.finditer(text):
        token = match.group("token")
        if token.isdigit() and len(token) == 12:
            references.setdefault(token, (match.group(), None))
        elif token.isdigit() and 10 <= len(token) <= 14:
            warnings.append(
                f"the reference {token} has {len(token)} digits, and a UPI or IMPS reference has "
                "12: check it against your bank's app or statement"
            )
        elif len(token) == 12 and _LOOKALIKE.fullmatch(token) and sum(map(str.isdigit, token)) >= 9:
            warnings.append(
                f"the reference {token} has letters among its digits, so it may be misread: "
                "check it against your bank's app or statement"
            )
        elif _NEFT_UTR.fullmatch(token) and re.search(r"\bUTR\b|\bNEFT\b|\bRTGS\b", text, re.I):
            references.setdefault(token, (match.group(), _neft_or_rtgs(text)))
    for pattern, rail in ((_REF_NARRATION, None), (_NEFT_NARRATION, "neft")):
        for match in pattern.finditer(text):
            token = match.group("token")
            references.setdefault(
                token, (match.group(), _neft_or_rtgs(text) if rail else _upi_or_imps(match.group()))
            )
    if (unlabelled := _UNLABELLED_12.search(text)) and unlabelled["token"] not in references:
        warnings.append(
            f"{unlabelled['token']} may be the bank's reference, but it is labelled as an app's "
            "transaction ID: check it in your bank's app"
        )
    if len(references) > 1:
        warnings.append(
            f"more than one reference ({', '.join(references)}): check which one is the payment's"
        )
        return None, None
    if not references:
        return None, None
    ((reference, (text_found, rail)),) = references.items()
    found["reference"] = text_found
    return reference, rail


def _neft_or_rtgs(text: str) -> Rail | None:
    neft, rtgs = re.search(r"\bNEFT\b", text, re.I), re.search(r"\bRTGS\b", text, re.I)
    if bool(neft) != bool(rtgs):
        return Rail.NEFT if neft else Rail.RTGS
    return None


def _upi_or_imps(narration: str) -> Rail:
    return Rail.IMPS if narration.upper().startswith("IMPS") else Rail.UPI


def _rail(text: str, card: str | None) -> Rail | None:
    first = _RAILS.search(text)
    if first is not None:
        word = first.group().upper()
        return Rail.CARD if word == "CARD" else Rail(word)
    if _UPI_ID.search(text):
        return Rail.UPI
    return Rail.CARD if card is not None else None


def _accounts(
    text: str, kind: Kind | None, found: dict[str, str], warnings: list[str]
) -> tuple[str | None, str | None]:
    """The victim's account and the other side's, by their last digits. Money that left goes
    *to* the other side ("to A/c XX5678"); money that came in comes *from* (or *by*) it."""
    incoming = kind in (Kind.CREDIT, Kind.REVERSAL)
    theirs_word = ("from", "by") if incoming else ("to",)
    ours: dict[str, str] = {}
    theirs: dict[str, str] = {}
    for match in _ACCOUNT.finditer(text):
        before = _SIDE_BEFORE.search(text[max(0, match.start() - 14) : match.start()])
        word = before.group("word").lower() if before else None
        payee = not incoming and _PAYEE_BEFORE.search(
            text[max(0, match.start() - 45) : match.start()]
        )
        side = theirs if word in theirs_word or payee else ours
        side.setdefault(match.group("last"), match.group())
    picked = []
    for side, name in ((ours, "account"), (theirs, "other_account")):
        if len(side) > 1:
            warnings.append(f"more than one account ({', '.join(side)}): check which is which")
            picked.append(None)
        elif side:
            ((last, text_found),) = side.items()
            found[name] = text_found
            picked.append(last)
        else:
            picked.append(None)
    return picked[0], picked[1]


def _other_upi(
    text: str, kind: Kind | None, found: dict[str, str], warnings: list[str]
) -> str | None:
    """The other side's UPI ID. A receipt shows both sides: money sent goes *to* them and comes
    *from* the victim; money received comes *from* (or *by*) them."""
    theirs: list[re.Match[str]] = []
    for match in _UPI_ID.finditer(text):
        before = list(_DIRECTION.finditer(text[max(0, match.start() - 30) : match.start()]))
        word = before[-1].group().lower() if before else None
        if word is None:
            theirs.append(match)
        elif kind in (Kind.CREDIT, Kind.REVERSAL):
            if word in ("from", "by"):
                theirs.append(match)
        elif word == "to" or kind is Kind.REQUEST:
            theirs.append(match)
    ids = dict.fromkeys(match.group("vpa") for match in theirs)
    if len(ids) > 1:
        warnings.append(f"more than one UPI ID ({', '.join(ids)}): check who got the money")
        return None
    if not ids:
        return None
    found["other_upi"] = theirs[0].group("vpa")
    return theirs[0].group("vpa")


def _one(
    pattern: re.Pattern[str], text: str, group: str, name: str, found: dict[str, str]
) -> str | None:
    values = {m.group(group): m.group() for m in pattern.finditer(text)}
    if len(values) != 1:
        return None
    ((value, text_found),) = values.items()
    found[name] = text_found
    return value


# ------------------------------------------------------------------ more than one message


def same_payment(a: Payment, b: Payment) -> bool | None:
    """True when two messages show the same payment (an SMS and a screenshot of it): the same
    reference and kind. None when it can't be told: no reference, but the same amount, day and
    other side, so the victim is asked (a fraudster often takes the same amount twice)."""
    if a.reference is not None and b.reference is not None:
        return a.reference == b.reference and a.kind is b.kind
    if (a.kind, a.amount, a.on) == (b.kind, b.amount, b.on) and a.amount is not None:
        a_side = a.other_upi or a.other_account or a.card
        b_side = b.other_upi or b.other_account or b.card
        if a_side == b_side:
            return None
    return False


@dataclass(frozen=True)
class Totals:
    """What the payments the victim confirmed add up to, for the case's facts."""

    taken: Decimal  # the fraud's debits
    back: Decimal  # money given back from the fraud
    first: date | None  # the first and last day of the fraud's debits; None if there are none
    last: date | None
    credit_card: bool


def totals(fraud: list[Payment], back: list[Payment]) -> Totals | None:
    """Exact sums (Decimal, no rounding) of the confirmed payments; None if there are none.
    Money given back counts even with no debit added: the victim may have told the agent the
    loss, and added only the refund's SMS."""
    if not fraud and not back:
        return None
    if any(p.amount is None or p.on is None for p in (*fraud, *back)):
        raise ValueError("a confirmed payment needs its amount and date")
    days = [p.on for p in fraud if p.on is not None]
    return Totals(
        taken=sum((p.amount for p in fraud if p.amount is not None), Decimal(0)),
        back=sum((p.amount for p in back if p.amount is not None), Decimal(0)),
        first=min(days, default=None),
        last=max(days, default=None),
        credit_card=any(p.credit_card for p in fraud),
    )


# ------------------------------------------------------------------ what the victim decided


class Status(StrEnum):
    FOUND = "found"  # read, not decided yet
    FRAUD = "fraud"  # the victim confirmed: part of the fraud, and the details are right
    NOT_FRAUD = "not_fraud"  # the victim's own genuine payment
    WRONG = "wrong"  # the victim said the details read are wrong
    BACK = "back"  # money given back from the fraud, confirmed by the victim
    NOT_BACK = "not_back"  # money in, but not from the fraud, or not really received
    NOT_COUNTED = "not_counted"  # failed, a request, an OTP message, unclear, or someone else's
    SAME = "same"  # the same payment as one already in the case


# Payments that count towards the case's facts.
COUNTED = frozenset({Status.FRAUD, Status.BACK})
# Payments a later one can be the same as: not ones that were misread or set aside.
COMPARABLE = frozenset({Status.FOUND, Status.FRAUD, Status.NOT_FRAUD, Status.BACK, Status.NOT_BACK})


@dataclass(frozen=True)
class Recorded:
    """A payment as stored: its id ("p1"), the evidence it was read from ("e1"), and what the
    victim decided about it."""

    id: str
    evidence: str
    payment: Payment
    status: Status = Status.FOUND
    same_as: str | None = None  # for SAME: the payment it repeats
