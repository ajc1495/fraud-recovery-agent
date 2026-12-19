"""What a reply asks the victim, in code.

Counting question marks would be unfair. In live replies, "If yes, on what date?" follows up the
question before it; "Did you share an OTP? Did you click a link?" are options for one question;
and "Will the bank refund the whole ₹1,20,000?" is a heading that repeats the victim's question.
So questions are grouped by what they ask about.
"""

import re

from fraud_recovery.safety import plain_text

# What a question asks about. The first four are named after the fact that answers them.
_TOPICS = {
    "transaction_date": re.compile(
        r"\b(?:when did|(?:what|which|exact) (?:exact )?(?:date|day))\b",
        re.IGNORECASE,
    ),
    "gross_loss_inr": re.compile(
        r"\bhow much\b(?!.{0,30}\b(?:back|recover))|\b(?:what|exact|total)\b.{0,20}\bamount\b"
        r"|\bkitn[ae] (?:paise|paisa|rupay|amount)",
        re.IGNORECASE,
    ),
    "how_money_left": re.compile(
        r"\bhow\b.{0,20}\b(?:money|amount|₹[\d,]+|payment|transaction)\b.{0,20}"
        r"\b(?:leave|left|taken|go|happen|made)\b"
        r"|\b(?:share|shared|give|given|gave|enter|entered)\b.{0,60}"
        r"\b(?:otp|pin|passwords?|codes?|credentials|card details)\b"
        r"|\bclick(?:ed)?\b.{0,20}\blink\b|\bwithout (?:your knowledge|any action|you)\b"
        r"|\b(?:someone else|yourself)\b.{0,40}\b(?:payment|transfer|money)\b"
        r"|\b(?:payment|transfer|money)\b.{0,40}\b(?:someone else|yourself)\b",
        re.IGNORECASE,
    ),
    "bank_complaint_number": re.compile(r"\bcomplaint\b.{0,20}\b(?:number|id)\b", re.IGNORECASE),
    "reported": re.compile(
        r"\b(?:report|contact|call|inform|told|spoke|file|complain|block)\w*\b.{0,80}"
        r"\b(?:bank|1930|cyber|card|upi)\b",
        re.IGNORECASE,
    ),
}
# A sentence ending in "?"; a full stop inside "cybercrime.gov.in" or "e.g.," doesn't end one.
_QUESTION = re.compile(r"(?:[^.?!\n]|[.!](?!\s))*\?")
_BULLET = re.compile(r"^\s*[-*\u2022\u2013](?!\*)\s*")
_FOLLOW_UP = re.compile(r"^\W*(?:if (?:yes|so|not)|and if)\b", re.IGNORECASE)
_HEADING = re.compile(r"^\s*(?:#|\*\*[^*]+\*\*\W*$)")
# "**Will the police arrest you?**" over the answer: the victim's question, not one to them.
_ANSWERED = re.compile(r"^\W*(?:will|why|is|are|can|should|what happens)\b", re.IGNORECASE)
_YOU = re.compile(r"\b(?:you|your|aap|aapne|aapka|aapke)\b", re.IGNORECASE)


def questions(reply: str) -> list[tuple[str, frozenset[str]]]:
    """Each separate question, with what it asks about (empty for anything else)."""
    out: list[tuple[str, frozenset[str]]] = []
    led = False  # the last question had no bullet, so bullets under it are its options
    for line in reply.splitlines():
        heading = _HEADING.match(line) is not None
        bullet = _BULLET.match(line) is not None
        for match in _QUESTION.finditer(plain_text(line)):
            text = match.group().strip()
            if len(text.split()) < 3 or (
                heading and (_ANSWERED.match(text) or not _YOU.search(text))
            ):
                continue  # "Why?", or a heading that repeats what the victim asked
            about = frozenset(name for name, p in _TOPICS.items() if p.search(text))
            if "reported" in about:  # "on what date did you contact the bank?"
                about -= {"transaction_date"}
            if out and _FOLLOW_UP.match(text):  # "If yes, on what date?": still the last topic
                out[-1] = (f"{out[-1][0]} {text}", out[-1][1])
            elif out and (about & out[-1][1] or (bullet and led)):
                out[-1] = (f"{out[-1][0]} {text}", out[-1][1] | about)
            else:
                out.append((text, about))
                led = not bullet
    return out


def asked_again(reply: str, saved: set[str]) -> list[str]:
    """Questions about a fact that is already saved. One that states a date or an amount
    ("₹15,000 on 2 January, is that right?") is a check, not a repeat."""
    return [
        text
        for text, about in questions(reply)
        if (known := about & saved)
        and not (known <= {"transaction_date", "gross_loss_inr"} and re.search(r"\d", text))
    ]
