import pytest
from pydantic import ValidationError

from fraud_recovery.contacts import load_contact_book, parse_contact_book
from fraud_recovery.rules import load_rule_book


def contact(contact_id: str = "x", kind: str = "phone", value: str = "1930") -> str:
    return f"""
[[contact]]
id = "{contact_id}"
name = "N"
kind = "{kind}"
value = "{value}"
purpose = "P"
rule_ids = ["r.one"]
verified_on = 2026-12-14
"""


def test_every_contact_is_backed_by_existing_rule_cards():
    rules = load_rule_book()
    book = load_contact_book()
    assert len(book.contacts) >= 5
    for item in book.contacts.values():
        for rule_id in item.rule_ids:
            rules.card(rule_id)  # raises if missing


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1930", "ncrp_helpline"),
        (" 19 30 ", "ncrp_helpline"),
        ("14448", "rbi_contact_centre"),
        ("https://cybercrime.gov.in", "ncrp_portal"),
        ("cybercrime.gov.in", "ncrp_portal"),
        ("https://www.CyberCrime.gov.in/Webform/Index.aspx", "ncrp_portal"),
        ("cms.rbi.org.in", "rbi_cms_portal"),
        ("CRPC@RBI.ORG.IN", "rbi_crpc_email"),
    ],
)
def test_official_contacts_match_in_any_common_spelling(value, expected):
    match = load_contact_book().match(value)
    assert match is not None and match.id == expected


@pytest.mark.parametrize(
    "value",
    [
        "cybercrime.gov.in.example.com",  # official name used as a prefix
        "cybercrime-gov.in",  # look-alike domain
        "https://cybercrime.gov.in@example.com",  # the real host here is example.com
        "https://example.com/cybercrime.gov.in",  # official name only in the path
        "scam@cms.rbi.org.in",  # an email on an official host is not the official website
        "rbi.org.in",  # not on the list, even though it is RBI's
        "1800-1930",  # contains 1930 but is a different number
        "",
    ],
)
def test_look_alikes_and_unknown_contacts_do_not_match(value):
    assert load_contact_book().match(value) is None


@pytest.mark.parametrize(
    ("kind", "value"),
    [("phone", "19a0"), ("website", "http://insecure.example.org"), ("email", "no-at-sign")],
)
def test_badly_formed_values_are_rejected(kind, value):
    with pytest.raises(ValidationError, match="badly formed"):
        parse_contact_book(contact(kind=kind, value=value))


def test_duplicate_contact_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        parse_contact_book(contact("x") + contact("x"))


def test_unknown_contact_gives_clear_error():
    with pytest.raises(KeyError, match="unknown contact"):
        load_contact_book().contact("does_not_exist")
