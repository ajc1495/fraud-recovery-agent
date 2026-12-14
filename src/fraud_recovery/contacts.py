"""Official contacts: the allowlist of numbers, websites, emails and addresses we may show.

Fraud victims are often scammed a second time, by fake helplines and "recovery agents" found
through web searches. So the agent never writes a contact from memory. It can only point to
contacts in this list, and each one is backed by rule cards. `match` lets a safety check confirm
that a number, link or email is on the list, without being fooled by look-alikes such as
`cybercrime.gov.in.example.com`.
"""

import re
import tomllib
from datetime import date
from enum import StrEnum
from functools import cache
from importlib.resources import files
from typing import Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ContactKind(StrEnum):
    PHONE = "phone"
    WEBSITE = "website"
    EMAIL = "email"
    POSTAL = "postal"


_PHONE = re.compile(r"^\d{3,15}$")
_EMAIL = re.compile(r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$")


class Contact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    kind: ContactKind
    value: str
    purpose: str
    hours: str | None = None
    rule_ids: tuple[str, ...] = Field(min_length=1)
    verified_on: date

    @model_validator(mode="after")
    def _check_value(self) -> Self:
        if not _well_formed(self.kind, self.value):
            raise ValueError(f"{self.kind} contact {self.id} has a badly formed value")
        return self


def _well_formed(kind: ContactKind, value: str) -> bool:
    match kind:
        case ContactKind.PHONE:
            return bool(_PHONE.match(value))
        case ContactKind.WEBSITE:
            return value.startswith("https://") and _host(value) is not None
        case ContactKind.EMAIL:
            return bool(_EMAIL.match(value))
        case ContactKind.POSTAL:
            return bool(value.strip())


def _host(url: str) -> str | None:
    """The host name of a URL, lower-cased and without 'www.'; None if there isn't one.

    A URL with a user part (`https://name@host`) gets None: that form is used to disguise links.
    """
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        return None
    if not host or parts.username is not None:
        return None
    return host.rstrip(".").removeprefix("www.")


def _normalise(kind: ContactKind, value: str) -> str | None:
    match kind:
        case ContactKind.PHONE:
            return re.sub(r"[\s()-]", "", value)
        case ContactKind.WEBSITE:
            return _host(value)
        case ContactKind.EMAIL:
            return value.strip().lower()
        case ContactKind.POSTAL:
            return " ".join(value.lower().split())


class ContactBook(BaseModel):
    model_config = ConfigDict(frozen=True)

    contacts: dict[str, Contact]

    def contact(self, contact_id: str) -> Contact:
        try:
            return self.contacts[contact_id]
        except KeyError:
            raise KeyError(f"unknown contact: {contact_id}") from None

    def match(self, value: str) -> Contact | None:
        """The official contact this value points to, or None if it isn't on the list.

        Phone numbers ignore spaces and dashes; websites must have exactly the same host name
        (any page on it is fine); emails ignore case.
        """
        for contact in self.contacts.values():
            wanted = _normalise(contact.kind, contact.value)
            if wanted is not None and _normalise(contact.kind, value) == wanted:
                return contact
        return None


def parse_contact_book(text: str) -> ContactBook:
    contacts: dict[str, Contact] = {}
    for item in tomllib.loads(text).get("contact", []):
        contact = Contact.model_validate(item)
        if contact.id in contacts:
            raise ValueError(f"duplicate contact id: {contact.id}")
        contacts[contact.id] = contact
    return ContactBook(contacts=contacts)


@cache
def load_contact_book() -> ContactBook:
    """The contact list shipped with the package (read once, then cached)."""
    text = files("fraud_recovery").joinpath("data", "contacts.toml").read_text(encoding="utf-8")
    return parse_contact_book(text)
