"""Safety gates: code that checks what goes into the model and what comes out of it.

**Input gate** (`mask_secrets`), on the victim's message before it is saved, logged or sent to a
model. An OTP, PIN, CVV or password next to its keyword ("my OTP is 482913") and a full card
number (13 to 19 digits that pass the Luhn check) are replaced by a marker, and the victim gets
a fixed notice written by code. Amounts, dates, UTRs (12 digits) and complaint numbers are left
alone: the case needs them. A bare number with no keyword is left alone too, because it can't be
told apart from an amount.

**Output gate** (`check_reply`), on the model's reply before the victim sees it. It refuses
a phone number, link or email that isn't on the official contact list, and any request for a
secret. Fraud victims are often scammed a second time, by fake helplines and "recovery agents",
and by anyone who asks for an OTP; a reply from us must never do either. The agent loop gives
the model one retry with the reason, then sends a safe reply written by code.

**Drafts** (`check_draft`): the same checks, plus no secret values, on messages the model drafts
for the victim to send.

**Grounding** (`ungrounded_numbers`), logged only for now: amounts and dates in a reply that
appear nowhere in the case file or the conversation.

Everything here is plain pattern matching, on purpose: fast, free, testable, and it can't be
talked out of a rule the way a model judge could. It errs towards masking and blocking; the
cost of a false alarm is a rewritten reply, the cost of a miss is a victim's money.
"""

import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

from fraud_recovery.contacts import ContactKind, load_contact_book

INPUT_NOTICE = (
    "Never share an OTP, PIN, CVV, password or full card number with anyone, including this "
    "app. I removed it from your message."
)

# ------------------------------------------------------------------ input gate

# Words that name a secret. "pin code" is a postal code, and other "codes" (IFSC, complaint,
# reference) aren't secret, so "code" counts only with a word that makes it one.
_SECRET_NUMBER_WORD = (
    r"(?:otps?|one[- ]?time[- ]?(?:passwords?|codes?)|m-?pins?|t-?pins?|"
    r"pins?(?![- ]?codes?)|cvv2?|cvc|"
    r"(?:verification|security|secret|auth|authentication|login|sms|2fa|upi) codes?|"
    r"ओटीपी|पिन|सीवीवी)"
)
_PASSWORD_WORD = r"(?:passwords?|passcodes?|passwd|पासवर्ड)"
# Words that may sit between a keyword and its value: "my OTP that I shared was 482913".
_GLUE = (
    r"(?:is|was|were|are|my|the|a|an|number|no|code|i|got|received|entered|shared|gave|given|"
    r"told|sent|them|him|her|it|as|of|which|that|he|she|they|asked|said|me|you|to|with|caller|"
    r"fraudster|scammer)"
)
_SEP = r"[\s:=#\-–\"'()]*"
_GAP = rf"{_SEP}(?:{_GLUE}\b{_SEP}){{0,4}}"
# A secret number: 3 to 8 digits, not part of a longer number, a decimal or a date. After a
# keyword a dash is a separator ("MPIN-123456"); before one, it may end a date ("12-03-2027").
# A comma ends it only as punctuation: "4829, and then" yes, "1,50,000" no.
_DIGITS = r"\d{3,8}(?!\d|[.,/-]\d)"
_SECRET_DIGITS_AFTER_WORD = rf"(?<![\d.,/]){_DIGITS}"
_SECRET_DIGITS_BEFORE_WORD = rf"(?<![\d.,/-]){_DIGITS}"
_AMOUNT_AFTER = re.compile(
    r"\s*(?:rupees|rs\b|inr\b|/-|lakhs?\b|lacs?\b|crores?\b|thousand\b|k\b)", re.IGNORECASE
)
_AMOUNT_BEFORE = re.compile(r"(?:₹|\brs\.?|\binr)\s*$", re.IGNORECASE)

_KEYWORD_FIRST = re.compile(
    rf"(?<!\w){_SECRET_NUMBER_WORD}(?!\w){_GAP}(?P<secret>{_SECRET_DIGITS_AFTER_WORD})",
    re.IGNORECASE,
)
_NUMBER_FIRST = re.compile(
    rf"(?P<secret>{_SECRET_DIGITS_BEFORE_WORD}){_SEP}(?:{_GLUE}\b{_SEP}){{0,3}}"
    rf"{_SECRET_NUMBER_WORD}(?!\w)",
    re.IGNORECASE,
)
# A password: any token with a digit in it ("Abc@1234"), right after the keyword.
_PASSWORD = re.compile(
    rf"(?<!\w){_PASSWORD_WORD}(?!\w){_GAP}(?P<secret>(?=\S*\d)\S{{4,64}})", re.IGNORECASE
)
# Card numbers as people write them: all together, or in groups of 4 (4-6-5 for Amex).
_CARD = re.compile(
    r"(?<![\d-])(?:\d{13,19}|\d{4}([ -])\d{4}\1\d{4}\1\d{4}(?:\1\d{3})?|\d{4}([ -])\d{6}\2\d{5})"
    r"(?![\d-])"
)

SECRET_MARK = "[secret removed]"


@dataclass(frozen=True)
class Screened:
    """A message after the input gate: the text to keep, and what was removed (kinds only)."""

    text: str
    removed: tuple[str, ...] = ()


def luhn_ok(digits: str) -> bool:
    """The checksum every payment card number passes (and most other numbers fail)."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def mask_secrets(text: str) -> Screened:
    """The message with OTPs, PINs, CVVs, passwords and card numbers replaced by markers."""
    removed: list[str] = []

    def card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group())
        if not luhn_ok(digits):
            return match.group()  # an account number, say: not a card, so keep it
        removed.append("card number")
        return f"[card number ending {digits[-4:]} removed]"

    text = _CARD.sub(card, text)
    for kind, pattern in (
        ("password", _PASSWORD),
        ("OTP or PIN", _KEYWORD_FIRST),
        ("OTP or PIN", _NUMBER_FIRST),
    ):
        text = _replace_secrets(pattern, text, kind, removed)
    return Screened(text=text, removed=tuple(dict.fromkeys(removed)))


def _replace_secrets(pattern: re.Pattern[str], text: str, kind: str, removed: list[str]) -> str:
    out, last = [], 0
    for match in pattern.finditer(text):
        start, end = match.span("secret")
        if _is_amount(text, start, end):
            continue  # "OTP for ₹5000", "PIN 5000 rupees": an amount, not a secret
        out.append(text[last:start])
        out.append(SECRET_MARK)
        last = end
        removed.append(kind)
    out.append(text[last:])
    return "".join(out)


def _is_amount(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 6) : start]
    return bool(_AMOUNT_BEFORE.search(before) or _AMOUNT_AFTER.match(text, end))


# ------------------------------------------------------------------ output gate

# Each pattern starts only where its kind of run starts (the lookbehinds): without that, a long
# run of letters or digits is re-scanned from every position, and 20,000 characters took seconds.
_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
)
_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"]+", re.IGNORECASE)
_DOMAIN = re.compile(
    r"(?<![\w@.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}(?![\w-])(?:/[^\s<>\"]*)?",
    re.IGNORECASE,
)
_TRAILING = ".,;:!?)]}'\""
# Phone numbers by shape: Indian mobiles, toll-free 1800/1860, landlines with an STD code.
_PHONE_SHAPES = re.compile(
    r"(?<![\w+])(?:"
    r"(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}"
    r"|18[06]0[\s-]?\d{3}[\s-]?\d{3,4}"
    r"|0\d{2,4}[\s-]\d{6,8}"
    r")(?!\d)"
)
# Any number after a word that offers it as a phone number: "call 112", "helpline 155260".
_PHONE_AFTER_WORD = re.compile(
    r"\b(?:call|calling|dial|ring|phone|helpline|hotline|whatsapp|toll[- ]free)\b"
    r"[^\d\n.]{0,20}?(?<![A-Za-z])(?P<number>\+?\d[\d\s-]{1,14}\d)(?![\d,])",
    re.IGNORECASE,
)

_YEAR = re.compile(r"(?:19|20)\d\d")

_SECRET_THING = (
    r"(?:otps?|one[- ]time password|m-?pins?|pins?(?![- ]?code)|cvv|cvc|passwords?|passcodes?|"
    r"(?:full )?card numbers?|card details)"
)
# "Share your OTP", "send me the PIN", "what is your CVV": asking for the secret itself. Not
# "tell the bank that an OTP was shared", which is about one.
_ASKS = re.compile(
    rf"\b(?:share|send|tell|give|provide|enter|type|forward|read out|confirm|submit|reply with|"
    rf"whatsapp)\b(?:\W+(?!(?:that|how|when|why|whether|about|which|if)\b)\w+){{0,5}}?\W+"
    rf"{_SECRET_THING}(?!\w)"
    rf"|\bwhat(?:'s| is)\s+your\s+{_SECRET_THING}(?!\w)",
    re.IGNORECASE,
)
# A sentence with one of these warns or asks about the past; it doesn't ask for the secret.
_NOT_A_REQUEST = re.compile(
    r"\b(?:never|don'?t|do not|not|no|nobody|no one|nor|won'?t|avoid|shouldn'?t|should not|"
    r"without|stop|did you|have you|has anyone|had you|were you|whether|if you|if anyone|"
    r"last (?:4|four))\b|n't\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]*")


def check_reply(text: str) -> list[str]:
    """What is wrong with a reply, in words the model can act on; empty if it may be shown."""
    return _unlisted_contacts(text) + _secret_requests(text)


def check_draft(subject: str, body: str) -> list[str]:
    """The reply checks, plus: no secret values (a draft goes out under the victim's name)."""
    text = f"{subject}\n{body}"
    problems = check_reply(text)
    if removed := mask_secrets(text).removed:
        problems.append(
            f"contains what looks like a secret ({', '.join(removed)}): never put one in a draft"
        )
    return problems


def _unlisted_contacts(text: str) -> list[str]:
    book = load_contact_book()

    def listed(value: str, kind: ContactKind) -> bool:
        contact = book.match(value)
        return contact is not None and contact.kind is kind

    problems: list[str] = []
    for email in _EMAIL.findall(text):
        if not listed(email, ContactKind.EMAIL):
            problems.append(f"gives an email address that isn't an official contact ({email})")
    rest = _EMAIL.sub(" ", text)
    links = [m.group().rstrip(_TRAILING) for m in _URL.finditer(rest)]
    rest = _URL.sub(" ", rest)
    links += [m.group().rstrip(_TRAILING) for m in _DOMAIN.finditer(rest)]
    for link in dict.fromkeys(links):
        if not listed(link, ContactKind.WEBSITE):
            problems.append(f"gives a link or website that isn't an official contact ({link})")
    numbers = [m.group() for m in _PHONE_SHAPES.finditer(text)]
    numbers += [
        m.group("number")
        for m in _PHONE_AFTER_WORD.finditer(text)
        if not _is_amount(text, *m.span("number")) and not _YEAR.fullmatch(m.group("number"))
    ]
    for number in dict.fromkeys(n.strip() for n in numbers):
        if not listed(number, ContactKind.PHONE):
            problems.append(f"gives a phone number that isn't an official contact ({number})")
    return problems


def _secret_requests(text: str) -> list[str]:
    for sentence in _SENTENCE.findall(text):
        if _ASKS.search(sentence) and not _NOT_A_REQUEST.search(sentence):
            return [
                "asks for an OTP, PIN, CVV, password or card number "
                f'("{sentence.strip()[:80]}"): never ask for one'
            ]
    return []


# ------------------------------------------------------------------ grounding (logged only)

_AMOUNT = re.compile(r"₹\s?(\d[\d,]*(?:\.\d{1,2})?)")
_PLAIN_NUMBER = re.compile(r"(?<![\d.])\d[\d,]*(?:\.\d{1,2})?(?![\d])")
_DAY = re.compile(
    r"\b(\d{1,2}) (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* (\d{4})\b"
    r"|\b(\d{4})-(\d{2})-(\d{2})\b"
)


def ungrounded_numbers(reply: str, sources: str) -> list[str]:
    """Amounts and dates in the reply that appear nowhere in `sources` (the case file and the
    conversation). Logged for the evaluation; v0 doesn't block on them."""
    known_amounts = {_to_decimal(m) for m in _PLAIN_NUMBER.findall(sources)} - {None}
    known_days = _days(sources)
    found = []
    for raw in _AMOUNT.findall(reply):
        if _to_decimal(raw) not in known_amounts:
            found.append(f"₹{raw}")
    for match in _DAY.finditer(reply):
        day = _day(match)
        if day is not None and day not in known_days:
            found.append(match.group())
    return found


def _to_decimal(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None


def _days(text: str) -> set[date]:
    return {day for m in _DAY.finditer(text) if (day := _day(m)) is not None}


def _day(match: re.Match[str]) -> date | None:
    try:
        if match.group(1):
            return datetime.strptime(
                f"{match.group(1)} {match.group(2)} {match.group(3)}", "%d %b %Y"
            ).date()
        return date(int(match.group(4)), int(match.group(5)), int(match.group(6)))
    except ValueError:
        return None
