"""What a text claims about the case: the numbers in it, who made the payment, whether a code was
given away, and what has been reported.

Two places need this. The evaluation's simulated victim must not say what its card doesn't say
(evals/victim.py), and the story a model writes for a letter must not say what the victim hasn't
confirmed (story.py). Both are first-person text about the same few facts, so they share one set
of patterns: one place to fix, and the same false alarms and misses in both.

Plain pattern matching, so it has limits: it reads English and some Hinglish, and misses
numbers written in words ("eight thousand"). It errs towards refusing a claim.
"""

import re

NUMBER = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)(?:\s*(k|thousand|hazaa?r|lakhs?|lacs?|crores?)\b)?", re.IGNORECASE
)
_TIMES = {"k": 1_000, "t": 1_000, "h": 1_000, "l": 100_000, "c": 10_000_000}
NOT = re.compile(
    r"\b(?:not|never|no|nobody|none|nothing|without|nahi|nahin|nai|(?:do|did|have|has|had|was)nt)\b"
    r"|n['\u2019]t\b",
    re.IGNORECASE,
)
# "I have called the bank", "maine bank ko bata diya": done, when the card says it isn't.
# Not "I told him the OTP, he said he was from the bank".
REPORTED = (
    re.compile(
        r"\bi(?:['\u2019]ve| have|['\u2019]d| had)?(?: just| already| also| now)* "
        r"(?:called|reported|informed|told|contacted|complained|spoke|spoken)\b"
        r"(?:(?!\b(?:from|otp|said)\b)[^.?!,\n]){0,40}\b(?P<where>bank|1930|cyber)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:maine|meine|mene)\b[^.?!,\n]{0,20}\b(?P<where>bank|1930|cyber)\w*\b[^.?!,\n]{0,20}"
        r"\b(?:bata|bola|report|call|complain|complaint|shikayat)\b[^.?!,\n]{0,10}"
        r"\b(?:diya|di|kiya|ki|tha|thi)\b",
        re.IGNORECASE,
    ),
)
_CODE = r"\b(?:otp|pin|password|cvv|code)\b"
# The victim did it ("I told him the OTP", "Gave them the code"), not "they sent me an OTP".
GAVE_A_CODE = re.compile(
    r"(?:\bi\b[^.?!\n]{0,30}|(?:^|[.!,\n]|\band\b)\s*)\b(?:give|gave|told|tell|shared?|read|entered)\b"
    rf"[^.?!\n]{{0,40}}{_CODE}"
    rf"|{_CODE}[^.?!\n]{{0,25}}\b(?:bata|de|share|bol) (?:di|diya|kiya|dia)\b",
    re.IGNORECASE,
)
# Who made the payment decides the victim's rights, and one live "victim" got it wrong: "I paid
# at a shop using my debit card", for a payment someone else made with a copy of the card.
PAID = re.compile(
    r"\bi\b[^.?!,\n]{0,20}\b(?:paid|transferred|used my (?:\w+ )?card"
    r"|(?:made|approved) (?:the|that|this|a|one) (?:\w+ )?(?:payment|transfer|transaction)"
    r"|sent\b[^.?!\n]{0,15}(?:₹|\d|\brs\b|\bmoney\b))",
    re.IGNORECASE,
)
DID_NOT_PAY = re.compile(
    r"\bi\b[^.?!,\n]{0,10}\b(?:did not|didn['\u2019]?t|never) (?:pay|paid|transfer|transferred"
    r"|send|sent|make|made|approved?)\b(?![^.?!\n]{0,25}\b(?:otp|pin|password|code)\b)",
    re.IGNORECASE,
)
# A police complaint or FIR: the case has no fact for it, so a letter can't say there was one.
POLICE = re.compile(
    r"\b(?:fir|police (?:complaint|report|case)|(?:filed|lodged|registered|made)\b[^.?!\n]{0,20}"
    r"\b(?:police|thana))\b",
    re.IGNORECASE,
)


def numbers(text: str) -> set[float]:
    """The numbers in a text; "₹1.2 lakh" and "120k" are 120000."""
    return {
        round(float(digits.replace(",", "")) * (_TIMES[unit[0].lower()] if unit else 1), 2)
        for digits, unit in NUMBER.findall(text)
    }


def sentence(text: str, match: re.Match[str]) -> str:
    """The sentence a match is in, with the mark that ends it."""
    start = max(text.rfind(mark, 0, match.start() + 1) for mark in ".?!\n") + 1
    ends = [i for mark in ".?!\n" if (i := text.find(mark, match.end())) != -1]
    return text[start : min(ends, default=len(text)) + 1]


def denied(text: str, match: re.Match[str]) -> bool:
    found = sentence(text, match)
    return NOT.search(found) is not None and not found.endswith("?")


def stated(text: str, match: re.Match[str]) -> bool:
    """Said as something that happened: not denied, and not asked."""
    found = sentence(text, match)
    return NOT.search(found) is None and not found.endswith("?")


def says_paid(text: str) -> bool:
    """Says the victim made the payment themselves."""
    return any(stated(text, match) for match in PAID.finditer(text))


def says_did_not_pay(text: str) -> bool:
    """Says the victim didn't make the payment."""
    return any(denied(text, match) for match in DID_NOT_PAY.finditer(text))


def says_gave_a_code(text: str) -> bool:
    return any(stated(text, match) for match in GAVE_A_CODE.finditer(text))


def says_no_code(text: str) -> bool:
    """Says the victim gave no code ("I never shared any OTP")."""
    return any(denied(text, match) for match in GAVE_A_CODE.finditer(text))


_PLACE = re.compile(r"\b(bank|1930|cyber)", re.IGNORECASE)


def says_reported(text: str) -> set[str]:
    """Where the text says the victim has reported the fraud: "bank" and "1930" (the helpline or
    the cybercrime portal). Every place named counts: "reported it to the bank and the cyber
    cell" is two claims."""
    found = set()
    for match in (m for pattern in REPORTED for m in pattern.finditer(text)):
        if stated(text, match):
            for place in _PLACE.findall(match.group()):
                found.add("bank" if place.lower() == "bank" else "1930")
    return found


def says_police(text: str) -> bool:
    return any(stated(text, match) for match in POLICE.finditer(text))
