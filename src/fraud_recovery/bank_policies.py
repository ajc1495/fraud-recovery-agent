"""The banks' own customer-protection policies: the documents, and the passages search works on.

RBI's rules set what every bank must at least do for a customer who reports an unauthorised
electronic payment, and make every bank publish its own policy on top (approved by its board).
Some answers are only in that policy: what a bank does when a fraud is reported late, how it
counts the days, what it pays when it misses its own deadline. So the agent can quote the
victim's own bank, with the page.

The sources are listed in data/bank_policies.toml: the bank's official link, the file's SHA-256
and the date it was checked. The PDFs aren't in the repository (they are the banks'
documents): `fetch` downloads them, and a file whose hash changed is kept aside and not used,
because nobody has read the new version yet.

A passage (a "chunk") is a few of the policy's own numbered clauses, about a paragraph of text,
with the pages it came from. Search needs passages, not whole documents: a 30-page policy
always mentions "liability" somewhere, and the agent must quote the one clause that answers.
"""

import hashlib
import re
import tomllib
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from functools import cache
from importlib.resources import files
from pathlib import Path
from typing import NamedTuple

import httpx
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

# A passage: about 400 model tokens at most, inside the embedding model's 512. Measured against
# 180 and 250 words (evals/retrieval.py): a bank's clause on zero liability, its conditions and
# its table often need 250 words or more, and a passage that cuts them apart answers nothing.
MAX_WORDS = 300
MIN_WORDS = 60  # a heading alone, or a list of one-line items, joins the next section
# A passage cut because it was full starts with the last clauses of the one before, up to this
# many words: a table row cut from its amount ("All other SB accounts ... 10,000") is then whole
# in one of the two. Measured: 60 beat 0 and 90.
OVERLAP_WORDS = 60


class Policy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9]+$")
    bank: str
    aliases: tuple[str, ...] = Field(min_length=1)
    title: str
    version: str
    url: HttpUrl
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checked_on: date
    # The part indexed, as page ranges: the part on unauthorised electronic transactions.
    pages: tuple[tuple[int, int], ...] | None = Field(default=None, min_length=1)
    caution: str | None = None  # what the agent must say with a quote, e.g. that it may be old

    @model_validator(mode="after")
    def _check(self) -> "Policy":
        if self.url.scheme != "https":
            raise ValueError(f"policy {self.id}: the link must be https")
        last = 0
        for first, final in self.pages or ():
            if not last < first <= final:
                raise ValueError(f"policy {self.id}: page ranges must be in order, first <= last")
            last = final
        return self

    @property
    def citation(self) -> str:
        return f"{self.bank}, {self.title} ({self.version})"


@dataclass(frozen=True)
class PolicyBook:
    policies: dict[str, Policy]
    _names: dict[str, str]  # a normalised name or alias -> policy id

    def match(self, bank: str) -> Policy | None:
        """The policy of the bank a victim named, or None if we don't have that bank's."""
        found = self._names.get(normalise_bank(bank))
        return None if found is None else self.policies[found]

    @property
    def banks(self) -> list[str]:
        return [policy.bank for policy in self.policies.values()]


_NOISE = re.compile(r"\b(?:the|ltd|limited)\b|[^\w\s]")


def normalise_bank(name: str) -> str:
    """ "The HDFC Bank Ltd." -> "hdfc bank". Exact names only: "Bank of India" stays itself."""
    return " ".join(_NOISE.sub(" ", name.lower().replace("&", " and ")).split())


def parse_policy_book(text: str) -> PolicyBook:
    policies: dict[str, Policy] = {}
    names: dict[str, str] = {}
    for raw in tomllib.loads(text)["policy"]:
        policy = Policy.model_validate(raw)
        if policy.id in policies:
            raise ValueError(f"duplicate policy id: {policy.id}")
        policies[policy.id] = policy
        for name in (policy.bank, *policy.aliases):
            key = normalise_bank(name)
            if names.get(key, policy.id) != policy.id:
                raise ValueError(f"{name!r} names both {names[key]} and {policy.id}")
            names[key] = policy.id
    return PolicyBook(policies=policies, _names=names)


@cache
def load_policy_book() -> PolicyBook:
    """The list shipped with the package (read once, then cached)."""
    text = files("fraud_recovery").joinpath("data", "bank_policies.toml").read_text("utf-8")
    return parse_policy_book(text)


# ------------------------------------------------------------------ downloading


@dataclass(frozen=True)
class Fetched:
    policy: str
    status: str  # "ok", "changed" (kept aside, not used) or "failed"
    detail: str = ""


def pdf_path(folder: Path, policy: Policy) -> Path:
    return folder / policy.id / "policy.pdf"


def fetch_policies(folder: Path, client: httpx.Client | None = None) -> list[Fetched]:
    """Download every policy that isn't there yet, and check each file's SHA-256."""
    own = client is None
    client = client or httpx.Client(
        follow_redirects=True,
        timeout=60,
        headers={"User-Agent": "Mozilla/5.0 (compatible; fraud-recovery-agent)"},
    )
    results = []
    try:
        for policy in load_policy_book().policies.values():
            results.append(_fetch(folder, policy, client))
    finally:
        if own:
            client.close()
    return results


def _fetch(folder: Path, policy: Policy, client: httpx.Client) -> Fetched:
    path = pdf_path(folder, policy)
    if path.exists() and _sha256(path.read_bytes()) == policy.sha256:
        return Fetched(policy.id, "ok", "already there")
    try:
        response = client.get(str(policy.url))
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return Fetched(policy.id, "failed", str(exc))
    data = response.content
    if not data.startswith(b"%PDF-"):
        return Fetched(policy.id, "failed", "the link didn't return a PDF")
    path.parent.mkdir(parents=True, exist_ok=True)
    if _sha256(data) != policy.sha256:
        aside = path.with_name("changed.pdf")
        aside.write_bytes(data)
        return Fetched(
            policy.id,
            "changed",
            f"the bank changed the file: saved as {aside}, not used. Read it, then update "
            "sha256, version and checked_on in bank_policies.toml",
        )
    path.write_bytes(data)
    return Fetched(policy.id, "ok", "downloaded")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ reading and chunking


@dataclass(frozen=True)
class Chunk:
    policy: str  # the policy id
    first_page: int
    last_page: int
    section: str  # the numbered heading it falls under, or ""
    text: str

    @property
    def pages(self) -> str:
        if self.first_page == self.last_page:
            return f"page {self.first_page}"
        return f"pages {self.first_page}-{self.last_page}"


def read_pdf(path: Path, pages: tuple[tuple[int, int], ...] | None = None) -> list[tuple[int, str]]:
    """The text of each page (in the ranges given, or all), numbered from 1. Raises if the file
    isn't a readable PDF, or hasn't the pages asked for."""
    from pypdf import PdfReader  # only where policies are read, not on every import

    reader = PdfReader(path)
    count = len(reader.pages)
    ranges = pages or ((1, count),)
    if ranges[-1][1] > count:
        raise ValueError(f"{path} has {count} pages, not {ranges[-1][1]}")
    return [
        (number, reader.pages[number - 1].extract_text() or "")
        for first, last in ranges
        for number in range(first, last + 1)
    ]


_PAGE_MARK = re.compile(r"\bpage\s*\d+\s*(?:of|/)\s*\d+\b", re.IGNORECASE)
_RULE_LINE = re.compile(r"^[\s_\-–—=.·]*$")
# A clause starts a new block: "6.", "6.1", "a)", "(a)", "ii)", "(iv)", or a bullet.
_CLAUSE = re.compile(r"^(?:\d+(?:\.\d+)*\.?|\(?[a-z]\)|\(?[ivx]{1,4}\)|[•●▪◦*-])\s+\S", re.I)
# A numbered heading: "6. Points covered under the policy:", short and with no full stop inside.
_HEADING = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Za-z][^.]{2,80}:?$")
# A table-of-contents line: a numbered title ending in its page number ("6 ATM transactions 11").
_CONTENTS = re.compile(
    r"^\d+(?:\.\d+)*\.?\s+\D.{2,100}?(?:\.{3,}|…+|\s)\s*\d{1,3}(?:\s*-\s*\d{1,3})?$"
)
# Any short line with dot leaders before a page number ("1) Introduction.......3").
_LEADER = re.compile(r"[.…]{4,}\s*\d{1,3}(?:\s*-\s*\d{1,3})?$")
# On a contents page, any line that ends in a page number ("Grievances relating to ... 14-16").
_CONTENTS_PAGE = re.compile(r"\b(?:contents|index|page\s*no)\b", re.IGNORECASE)
_CONTENTS_TITLE = re.compile(r"^(?:table of )?(?:contents|index)\s*:?$", re.IGNORECASE)
_ENDS_IN_PAGE = re.compile(r"\D\s\d{1,3}(?:\s*-\s*\d{1,3})?$")
_SENTENCE_END = re.compile(r"(?<=[.;:])\s+")


def chunk_pages(policy: str, pages: list[tuple[int, str]]) -> list[Chunk]:
    """Passages of about MAX_WORDS words, cut at the policy's own clauses. Where pages are
    skipped (two ranges), a passage ends: none spans the gap."""
    chunks: list[Chunk] = []
    current: list[_Block] = []  # the pieces of the passage so far

    def close(keep: int = 0) -> None:
        """End the passage; the next one starts with its last pieces, up to `keep` words."""
        if current:
            text = " ".join(block.text for block in current)
            # Named after the last section in it: a short heading joins the clauses under it.
            first, last = current[0].first, current[-1].last
            chunks.append(Chunk(policy, first, last, current[-1].section, text))
            carried: list[_Block] = []
            for block in reversed(current):
                if sum(len(part.text.split()) for part in [block, *carried]) > keep:
                    break
                carried.insert(0, block)
            current[:] = carried

    for block in _blocks(pages):
        for piece in _pieces(block.text):
            size = len(piece.split())
            words = sum(len(part.text.split()) for part in current)
            if current:
                full = words + size > MAX_WORDS
                gap = block.first > current[-1].last + 1
                moved_on = block.section != current[-1].section and words >= MIN_WORDS
                if gap or moved_on:
                    close()
                elif full:
                    close(keep=min(OVERLAP_WORDS, MAX_WORDS - size))
            # A piece of a block that runs over a page is given the block's pages: a citation
            # may then name a page too many, never one too few.
            current.append(block._replace(text=piece))
    close()
    return chunks


class _Block(NamedTuple):
    first: int  # the pages it is on
    last: int
    section: str  # the heading it falls under
    text: str


def _blocks(pages: list[tuple[int, str]]) -> list[_Block]:
    """The text as clauses, with their pages and heading, without repeated headers."""
    repeated = _repeated_lines(pages)
    blocks: list[_Block] = []
    section = ""
    previous = 0
    for number, text in pages:
        gap = bool(blocks) and number > previous + 1
        if gap:  # skipped pages: what came before them doesn't carry on
            section = ""
        previous = number
        contents = _CONTENTS_PAGE.search(text) is not None
        for raw in text.splitlines():
            line = " ".join(_PAGE_MARK.sub(" ", raw).split())
            if not line or _RULE_LINE.match(line) or _shape(line) in repeated:
                continue
            short = len(line.split()) <= 15
            if short and (_CONTENTS.match(line) or _LEADER.search(line)):
                continue
            if contents and short and (_ENDS_IN_PAGE.search(line) or _CONTENTS_TITLE.match(line)):
                continue
            if _HEADING.match(line) and len(line.split()) <= 12:
                section = line.rstrip(":")
            if not blocks or gap or _CLAUSE.match(line) or blocks[-1].section != section:
                blocks.append(_Block(number, number, section, line))
                gap = False
            else:
                before = blocks[-1]
                blocks[-1] = before._replace(last=number, text=f"{before.text} {line}")
    return blocks


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line.lower())


def _repeated_lines(pages: list[tuple[int, str]]) -> set[str]:
    """Headers and footers: lines on most pages, and on 3 at least (digits ignored, so page
    numbers don't count)."""
    seen: Counter[str] = Counter()
    for _, text in pages:
        lines = {" ".join(_PAGE_MARK.sub(" ", raw).split()) for raw in text.splitlines()}
        seen.update({_shape(line) for line in lines if line})
    return {line for line, count in seen.items() if count >= max(3, 0.6 * len(pages))}


def _pieces(text: str) -> Iterable[str]:
    """A block, split at sentence ends if it is longer than a passage."""
    if len(text.split()) <= MAX_WORDS:
        yield text
        return
    piece: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        if piece and len(" ".join([*piece, sentence]).split()) > MAX_WORDS:
            yield " ".join(piece)
            piece = []
        while len(sentence.split()) > MAX_WORDS:  # a table row or a run-on: cut by words
            words = sentence.split()
            yield " ".join(words[:MAX_WORDS])
            sentence = " ".join(words[MAX_WORDS:])
        piece.append(sentence)
    if piece:
        yield " ".join(piece)


def policy_chunks(folder: Path) -> tuple[list[Chunk], list[str]]:
    """The passages of every policy whose file is there with the right hash, and what's
    missing."""
    chunks: list[Chunk] = []
    missing: list[str] = []
    for policy in load_policy_book().policies.values():
        path = pdf_path(folder, policy)
        if not path.exists() or _sha256(path.read_bytes()) != policy.sha256:
            missing.append(policy.id)
            continue
        chunks += chunk_pages(policy.id, read_pdf(path, policy.pages))
    return chunks, missing
