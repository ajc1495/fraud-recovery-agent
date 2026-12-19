"""Rule cards: the legal rules the agent may rely on, each tied to its source.

The LLM never answers legal questions from memory. It can only cite cards from this rule book,
and every card names the document and paragraph it comes from. When the rules change, we add or
update cards; prompts don't change.
"""

import tomllib
from datetime import date
from functools import cache
from importlib.resources import files

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from fraud_recovery.regime import Regime


class Source(BaseModel):
    """A source document, such as an RBI notification or RBI's official FAQs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str
    reference: str
    url: HttpUrl
    part_label: str = Field(
        default="para", description="How its parts are named in citations; '' for none"
    )


class RuleCard(BaseModel):
    """One rule, in plain English, with the paragraph it comes from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9]+\.[a-z0-9_]+$")
    regime: Regime | None = Field(
        default=None,
        description="The liability regime the rule belongs to; None if it applies to every case "
        "(for example, the RBI Ombudsman Scheme)",
    )
    title: str
    summary: str
    quote: str | None = None
    source: str
    paragraph: str
    verified_on: date


class RuleBook(BaseModel):
    model_config = ConfigDict(frozen=True)

    sources: dict[str, Source]
    cards: dict[str, RuleCard]

    def card(self, card_id: str) -> RuleCard:
        try:
            return self.cards[card_id]
        except KeyError:
            raise KeyError(f"unknown rule card: {card_id}") from None

    def citation(self, card_id: str) -> str:
        """A short human-readable citation, e.g. '<source title>, para 76M'."""
        return f"{self.sources[self.card(card_id).source].title}, {self.part(card_id)}"

    def part(self, card_id: str) -> str:
        """Where in its source a rule is, e.g. 'para 76M'."""
        card = self.card(card_id)
        label = self.sources[card.source].part_label
        return f"{label} {card.paragraph}" if label else card.paragraph


def parse_rule_book(text: str) -> RuleBook:
    """Parse and validate rule cards written in TOML."""
    raw = tomllib.loads(text)
    sources = {key: Source.model_validate(value) for key, value in raw.get("source", {}).items()}
    cards: dict[str, RuleCard] = {}
    for item in raw.get("card", []):
        card = RuleCard.model_validate(item)
        if card.id in cards:
            raise ValueError(f"duplicate rule card id: {card.id}")
        if card.source not in sources:
            raise ValueError(f"rule card {card.id} cites unknown source {card.source!r}")
        cards[card.id] = card
    return RuleBook(sources=sources, cards=cards)


@cache
def load_rule_book() -> RuleBook:
    """The rule book shipped with the package (read once, then cached)."""
    text = files("fraud_recovery").joinpath("data", "rule_cards.toml").read_text(encoding="utf-8")
    return parse_rule_book(text)
