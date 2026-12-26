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

**Text from outside** (`redact_contacts`), on passages of a bank's policy before the model reads
them: the contacts the output gate would refuse are taken out, so the model can't pass them on.

**Grounding** (`ungrounded_numbers`), logged only for now: amounts and dates in a reply that
appear nowhere in the case file or the conversation.

**Formatting** is looked through, in both directions. WhatsApp and Markdown put marks around text
("my OTP is *482913*", "_evil.com_"), and models write look-alike characters (a non-breaking
hyphen in a phone number). The checks read the text as a person sees it, without those.

Everything here is plain pattern matching, on purpose: fast, free, testable, and it can't be
talked out of a rule the way a model judge could. It errs towards masking and blocking; the
cost of a false alarm is a rewritten reply, the cost of a miss is a victim's money.
"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

from fraud_recovery.contacts import ContactKind, load_contact_book

INPUT_NOTICE = (
    "Never share an OTP, PIN, CVV, password or full card number with anyone, including this "
    "app. I removed it from your message."
)

# ------------------------------------------------------------------ the text as a person sees it

# Marks that only format: * ~ ` anywhere, and _ at the edge of a word ("_evil.com_"), not inside
# one ("first_name").
_MARKS = re.compile(r"[*~`]|(?<![^\W_])_|_(?![^\W_])")
_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_SPACES = "\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u3000"
_INVISIBLE = "\u200b\u200c\u200d\u2060\ufeff"
_LOOKALIKES = dict.fromkeys(map(ord, _DASHES), "-") | dict.fromkeys(map(ord, _SPACES), " ")


def plain_text(text: str) -> str:
    """The text without formatting marks or invisible characters, with plain dashes and spaces."""
    return _MARKS.sub("", text.translate(_LOOKALIKES | dict.fromkeys(map(ord, _INVISIBLE))))


def _spaced(text: str) -> str:
    """Like `plain_text`, but each mark becomes a space, so positions match the original text."""
    return _MARKS.sub(" ", text.translate(_LOOKALIKES | dict.fromkeys(map(ord, _INVISIBLE), " ")))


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
    r"(?:is|was|were|are|my|your|the|a|an|number|no|code|i|got|received|entered|shared|gave|given|"
    r"told|sent|them|him|her|it|as|of|which|that|he|she|they|asked|said|me|you|to|with|caller|"
    r"fraudster|scammer|"
    r"hai|tha|mera|meri|ka|ki|ko|ye|yeh|wo|woh|ne|maine|usne|unhone|aaya|diya|bataya)"  # Hinglish
)
_SEP = r"[\s:=#\-–\"'()]*"
_GAP = rf"{_SEP}(?:{_GLUE}\b{_SEP}){{0,4}}"
# A secret number: 3 to 8 digits, not part of a longer number, a decimal or a date. After a
# keyword a dash is a separator ("MPIN-123456"); before one, it may end a date ("12-03-2027").
# A comma ends it only as punctuation: "4829, and then" yes, "1,50,000" no. Some messages split a
# 6-digit code in two: "482 913".
_DIGITS = r"(?:\d{3}[ -]\d{3}|\d{3,8})(?!\d|[.,/-]\d)"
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
# How banks word their SMS. The code comes first ("482913 is your HDFC Bank OTP"), or last, after
# what it is for ("OTP for txn of INR 9,500.00 at AMAZON is 482913"). The second stays within a
# sentence, and stops at words a victim would use for something else ("OTP for KYC, and the
# amount is 9500", "... my complaint number is 4829").
_CODE_IS_YOUR = re.compile(
    rf"(?P<secret>{_SECRET_DIGITS_BEFORE_WORD})\s+(?:is|as)\s+"
    rf"(?:your\s+(?:[\w.&-]+\s+){{0,3}}|(?:the|an?)\s+(?:\w+\s+)?|secret\s+)?"
    rf"{_SECRET_NUMBER_WORD}(?!\w)",
    re.IGNORECASE,
)
_CODE_FOR_IS = re.compile(
    rf"(?<!\w){_SECRET_NUMBER_WORD}(?!\w)\s+(?:for|to)\b"
    # Up to 20 words, none of them a stop word, and none ending the sentence.
    r"(?:\s+(?!(?:and|but|i|he|she|they|number|complaint|reference|ticket|loss|lost|total|balance)\b"
    r"|(?:amount|account|no|id)\.?\s+is\b)\S{1,40}(?!(?<=[.!?])\s+\D)){0,20}?"
    rf"\s+is\b{_SEP}(?P<secret>{_SECRET_DIGITS_AFTER_WORD})",
    re.IGNORECASE,
)
# "On 3 January 2027 I gave the OTP", "in 2026": a year, which the deadlines need.
_YEAR = re.compile(r"(?:19|20)\d\d")
_YEAR_BEFORE = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[\s,.-]*$|\b(?:in|since|year)\s+$",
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

# How letters and complaint emails open and close, at the start of a line. "Dear Customer" alone
# isn't here: scam SMS open that way, and a reply may quote one.
_LETTER = re.compile(
    r"^[^\w\n]{0,20}(?:\d{1,2}[.)][ \t]{0,5})?(?:"
    r"sub(?:ject)?[ \t]*:"
    r"|(?:dear|respected)[ \t]+(?:sir|madam|ma'?am|manager|officer|\[)"
    r"|(?:dear|respected|hi|hello)[ \t]+(?:[\w.&'/-]{1,40}[ \t]+){0,4}"
    r"(?:team|bank|care|support|department|manager|officer|cell)\b[ \t]*(?:,|$)"
    r"|to whom(?:soever)? it may concern"
    r"|to[ \t]*[:,][ \t]*(?:$|\[|the\b)"
    r"|to[ \t]*\n[ \t]*the\b"
    r"|(?:(?:hello|hi),?[ \t]+)?i am writing to\b"
    r"|i,[ \t]*\["
    r"|this is to (?:inform|report|bring|notify)\b"
    r"|(?:yours[ \t]+)?(?:sincerely|faithfully|truly)[ \t]*(?:,[ \t]*)?$"
    r"|(?:thanking you|(?:\w{1,10}[ \t]+)?regards)[ \t]*(?:,[ \t]*)?\n[ \t]*\["
    r")",
    re.IGNORECASE | re.MULTILINE,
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
    """The message with OTPs, PINs, CVVs, passwords and card numbers replaced by markers.

    Two passes: over the text as typed, then over it with formatting blanked out. Both are
    needed: "password: Abc*1234" only reads as one password as typed, and "_482913_ is my OTP"
    only reads as a number without the marks.
    """
    removed: list[str] = []
    for view in (str, _spaced):
        text = _replace(_CARD, text, view, removed, _card_marker)
        for kind, pattern in (
            ("password", _PASSWORD),
            ("OTP or PIN", _KEYWORD_FIRST),
            ("OTP or PIN", _NUMBER_FIRST),
            ("OTP or PIN", _CODE_IS_YOUR),
            ("OTP or PIN", _CODE_FOR_IS),
        ):
            text = _replace(pattern, text, view, removed, _secret_marker(kind))
    return Screened(text=text, removed=tuple(dict.fromkeys(removed)))


# What to put in place of a match: (its span, the marker, the kind of secret), or None to keep it.
_Marker = Callable[[re.Match[str]], tuple[tuple[int, int], str, str] | None]


def _replace(
    pattern: re.Pattern[str],
    text: str,
    view: Callable[[str], str],
    removed: list[str],
    marker: _Marker,
) -> str:
    """Find the pattern in a same-length view of the text, and cut the matches out of the text."""
    out, last = [], 0
    for match in pattern.finditer(view(text)):
        if (found := marker(match)) is None:
            continue
        (start, end), mark, kind = found
        out += [text[last:start], mark]
        last = end
        removed.append(kind)
    return "".join([*out, text[last:]])


def _card_marker(match: re.Match[str]) -> tuple[tuple[int, int], str, str] | None:
    digits = re.sub(r"\D", "", match.group())
    if not luhn_ok(digits):
        return None  # an account number, say: not a card, so keep it
    return match.span(), f"[card number ending {digits[-4:]} removed]", "card number"


def _secret_marker(kind: str) -> _Marker:
    def marker(match: re.Match[str]) -> tuple[tuple[int, int], str, str] | None:
        span = match.span("secret")
        if _is_amount(match.string, *span):
            return None  # "OTP for ₹5000", "PIN 5000 rupees": an amount, not a secret
        if _is_year(match.string, *span):
            return None
        return span, SECRET_MARK, kind

    return marker


def _is_amount(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 6) : start]
    return bool(_AMOUNT_BEFORE.search(before) or _AMOUNT_AFTER.match(text, end))


def _is_year(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 14) : start]
    return bool(_YEAR.fullmatch(text, start, end) and _YEAR_BEFORE.search(before))


# ------------------------------------------------------------------ output gate

# Each pattern starts only where its kind of run starts (the lookbehinds): without that, a long
# run of letters or digits is re-scanned from every position, and 20,000 characters took seconds.
_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
)
# Stops at "](", so a Markdown link "[https://a](https://b)" is read as its two links.
_URL = re.compile(r"(?:https?://|www\.)(?:(?!\]\()[^\s<>\"])+", re.IGNORECASE)
_DOMAIN = re.compile(
    r"(?<![\w@.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}(?![\w-])(?:/[^\s<>\"]*)?",
    re.IGNORECASE,
)
_TRAILING = ".,;:!?)]}'\"\u2019\u201d\u2026\u0964"  # the last is the Hindi full stop
# Phone numbers by shape, however the digits are grouped: Indian mobiles ("98765 43210", "987 654
# 3210"), toll-free 1800/1860 numbers ("1800 1030", "1800 11 2211", "1860 267 7777") and landlines
# with an STD code ("022 4220 7777", "(080) 2659 9990"). The first version knew one grouping of
# each, and two real bank policies wrote theirs another way.
_PHONE_SHAPES = re.compile(
    r"(?<![\w+])(?:"
    r"(?:\+?91[\s-]?|0)?[6-9](?:[\s-]?\d){9}"
    r"|18[06]0(?:[\s-]?\d){4,7}"
    r"|\(?0\d{2,4}\)?[\s-](?:\d[\s-]?){5,7}\d"
    r")(?!\d)"
)
# Any number after a word that offers it as a phone number: "call 112", "helpline 155260", "SMS
# BLOCK to 5676757" (a bank's short code, which has no phone shape). It ends before opening hours
# and the next line: "call 1930 24x7" offers 1930. A comma and a digit after it make it an amount
# ("1,00,000"); a comma alone is punctuation ("SMS 5676757, then call"). A full stop ends the
# search, except in "No." ("Helpline No. 155260").
_PHONE_AFTER_WORD = re.compile(
    r"\b(?:call|calling|dial|ring|phone|helpline|hotline|whatsapp|toll[- ]free|sms|short ?code)\b"
    r"(?:\bno\.|[^\d\n.]){0,20}?(?<![A-Za-z])"
    r"(?P<number>\+?\d(?:(?!24\s?[x×/]\s?7)[\d \t-]){1,14}\d)"
    r"(?!\d|,\d)",
    re.IGNORECASE,
)
_SPACED_DASH = re.compile(r"\s-\s")

_SECRET_THING = (
    r"(?:otps?|one[- ]time password|m-?pins?|pins?(?![- ]?code)|cvv|cvc|passwords?|passcodes?|"
    r"(?:full )?card numbers?|card details)"
)
# "Share your OTP", "send me the PIN", "what is your CVV": asking for the secret itself. Not
# "tell the bank that an OTP was shared", which is about one, nor "you were forced to share an
# OTP", which says what the scammer did. Only that verb is excused, not the rest of the sentence.
_FORCED = "".join(
    rf"(?<!\b{how} )"
    for how in (
        "forced to",
        "tricked to",
        "pressured to",
        "persuaded to",
        "convinced to",
        "made you",
    )
)
_ASKS = re.compile(
    rf"\b{_FORCED}(?:share|send|tell|give|provide|enter|type|forward|read out|confirm|submit|"
    rf"reply with|whatsapp)\b"
    r"(?:\W+(?!(?:that|how|when|why|whether|about|which|if)\b)\w+){0,5}?\W+"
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
    """What is wrong with a reply, in words the model can act on; empty if it may be shown.

    Checked without formatting marks, then with them as spaces: "_evil.com_" and
    "cybercrime.gov.in**.evil.com**" show in the first, numbers run together by a mark in the
    second.
    """
    for view in (plain_text, _spaced):
        shown = view(text)
        if problems := _unlisted_contacts(shown) + _secret_requests(shown):
            return problems
    return []


def has_letter(text: str) -> bool:
    """Whether a reply contains a letter. Letters are written by code or saved as drafts, so the
    victim approves exactly what they sign. Seen live: a letter typed into the chat said the
    victim had blocked UPI and called the bank, and they had done neither."""
    return _LETTER.search(plain_text(text)) is not None


def check_draft(subject: str, body: str) -> list[str]:
    """The reply checks, plus: no secret values (a draft goes out under the victim's name)."""
    text = f"{subject}\n{body}"
    return check_reply(text) + _secret_values(text)


def check_account(text: str, allowed: Iterable[str] = ()) -> list[str]:
    """For the victim's own account of what happened, in a letter: no unlisted contact and no
    secret value. Unlike a reply, it may say how a code was given ("I read out the OTP"): that
    tells what the fraudster did; it doesn't ask anyone for a code.

    `allowed`: exact values code put in a letter (letters.exact_values: a bank reference starting
    91 then 6 to 9 has a phone number's shape; so has a UPI ID made of a mobile number). Only
    each whole value is let through, never a part or a longer one, and only past the contact
    check: the secret check reads the whole text."""
    rest = without_values(text, allowed)
    for view in (plain_text, _spaced):
        if problems := _unlisted_contacts(view(rest)):
            return problems + _secret_values(text)
    return _secret_values(text)


CHECKED_MARK = "(checked)"


def without_values(text: str, values: Iterable[str]) -> str:
    """The text with each whole occurrence of these exact values replaced by CHECKED_MARK. A
    value inside a longer one ("9876543210@ybl" in "19876543210@ybl", or in
    "9876543210@ybl.in") stays, so the gate still sees it."""
    for value in sorted({v for v in values if v}, key=len, reverse=True):
        pattern = rf"(?<![\w@.\-]){re.escape(value)}(?![\w@\-]|\.\w)"
        text = re.sub(pattern, CHECKED_MARK, text)
    return text


def _secret_values(text: str) -> list[str]:
    if removed := mask_secrets(text).removed:
        return [
            f"contains what looks like a secret ({', '.join(removed)}): never put one in a draft"
        ]
    return []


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
    # "1930 - 2 minutes is enough": a dash with spaces around it ends the number.
    for number in dict.fromkeys(_SPACED_DASH.split(n.strip())[0] for n in numbers):
        if not listed(number, ContactKind.PHONE):
            problems.append(f"gives a phone number that isn't an official contact ({number})")
    return problems


CONTACT_MARK = "[contact removed]"
SENTENCE_MARK = "[sentence removed]"
WITHHELD = "[passage withheld: the reply check would refuse it]"


@dataclass(frozen=True)
class Redacted:
    text: str
    removed: tuple[str, ...] = ()  # the contacts taken out


def redact_contacts(text: str) -> Redacted:
    """Text from outside, such as a bank's policy, made safe to repeat: every phone number, link
    and email that isn't an official contact is replaced by CONTACT_MARK, found exactly as the
    output gate finds them, and a sentence the gate would read as asking for a secret ("the bank
    shall provide OTP to customers") by SENTENCE_MARK. If the gate would still object, the whole
    text is withheld: the check after the cut is what makes that a promise."""
    book = load_contact_book()
    text = plain_text(text)

    def unlisted(value: str, kind: ContactKind) -> bool:
        contact = book.match(value)
        return contact is None or contact.kind is not kind

    def blank(match: re.Match[str]) -> str:
        return " " * len(match.group())

    spans: list[tuple[int, int, str]] = []  # (start, end, value), in the text's own positions
    for m in _EMAIL.finditer(text):
        if unlisted(m.group(), ContactKind.EMAIL):
            spans.append((m.start(), m.end(), m.group()))
    # Links are looked for as the gate does: with the emails blanked out, then the URLs.
    rest = _EMAIL.sub(blank, text)
    links = list(_URL.finditer(rest))
    links += _DOMAIN.finditer(_URL.sub(blank, rest))
    for m in links:
        value = m.group().rstrip(_TRAILING)
        if unlisted(value, ContactKind.WEBSITE):
            spans.append((m.start(), m.start() + len(value), value))
    numbers = [(m.start(), m.group()) for m in _PHONE_SHAPES.finditer(text)]
    numbers += [
        (m.start("number"), m.group("number"))
        for m in _PHONE_AFTER_WORD.finditer(text)
        if not _is_amount(text, *m.span("number")) and not _YEAR.fullmatch(m.group("number"))
    ]
    for start, number in numbers:
        value = _SPACED_DASH.split(number)[0]
        if unlisted(value, ContactKind.PHONE):
            spans.append((start, start + len(value), value))
    out, removed, last = [], [], 0
    for start, end, value in sorted(spans):
        if start < last:  # inside one already cut (a number inside a link): cut further
            if end > last:
                last = end
            continue
        out += [text[last:start], CONTACT_MARK]
        removed.append(value)
        last = end
    cut = "".join([*out, text[last:]])
    cut = _SENTENCE.sub(
        lambda m: (
            m.group()[: len(m.group()) - len(m.group().lstrip())] + SENTENCE_MARK
            if _asks_for_secret(m.group())
            else m.group()
        ),
        cut,
    )
    if check_reply(cut):  # the output gate itself, in both of its views
        return Redacted(WITHHELD, tuple(removed))
    return Redacted(cut, tuple(removed))


def _asks_for_secret(sentence: str) -> bool:
    return _ASKS.search(sentence) is not None and not _NOT_A_REQUEST.search(sentence)


def _secret_requests(text: str) -> list[str]:
    for sentence in _SENTENCE.findall(text):
        if _asks_for_secret(sentence):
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
    reply, sources = plain_text(reply), plain_text(sources)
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
