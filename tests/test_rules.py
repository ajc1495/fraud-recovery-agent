import pytest
from pydantic import ValidationError

from fraud_recovery.regime import Regime
from fraud_recovery.rules import load_rule_book, parse_rule_book

SOURCE = """
[source.s]
title = "Some Directions"
reference = "REF/1"
url = "https://example.org/doc"
"""


def card(card_id: str, source: str = "s") -> str:
    return f"""
[[card]]
id = "{card_id}"
regime = "rbi_2026"
title = "T"
summary = "S"
source = "{source}"
paragraph = "1"
verified_on = 2026-12-12
"""


def test_shipped_rule_book_loads_and_is_valid():
    book = load_rule_book()
    assert len(book.cards) >= 15
    for card_id, rule in book.cards.items():
        if card_id.startswith("rbi2026."):
            assert rule.regime is Regime.RBI_2026
        elif card_id.startswith("rbi2017."):
            assert rule.regime is Regime.RBI_2017
        else:  # the Ombudsman Scheme applies whatever the transaction date
            assert card_id.startswith("rbios2026.") and rule.regime is None


def test_citation_names_source_and_paragraph():
    citation = load_rule_book().citation("rbi2026.zero_liability_third_party")
    assert citation.endswith("Third Amendment Directions, 2026, para 76M")


def test_citation_of_a_faq_names_the_question():
    citation = load_rule_book().citation("rbios2026.filing_window")
    assert citation == "RBI FAQs on the Reserve Bank - Integrated Ombudsman Scheme, 2026, Q17"


def test_unknown_card_gives_clear_error():
    with pytest.raises(KeyError, match="unknown rule card"):
        load_rule_book().card("rbi2026.does_not_exist")


def test_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        parse_rule_book(SOURCE + card("x.one") + card("x.one"))


def test_card_must_cite_a_known_source():
    with pytest.raises(ValueError, match="unknown source"):
        parse_rule_book(SOURCE + card("x.one", source="missing"))


def test_badly_formed_id_is_rejected():
    with pytest.raises(ValidationError):
        parse_rule_book(SOURCE + card("No Spaces Allowed"))
