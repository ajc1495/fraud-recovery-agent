"""The tool registry (never raises, readable errors) and each of the first tools."""

import json
import logging
from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from pydantic import BaseModel

from fraud_recovery import retrieval
from fraud_recovery.bank_policies import Chunk, load_policy_book
from fraud_recovery.case import Case, FactsUpdate
from fraud_recovery.contacts import load_contact_book
from fraud_recovery.deadlines import BankOutcome, MoneyLeft
from fraud_recovery.letters import bank_complaint, bank_complaint_requests
from fraud_recovery.llm import ToolCall
from fraud_recovery.prompts import system_prompt
from fraud_recovery.retrieval import PolicyIndex, build_index, unit
from fraud_recovery.rules import load_rule_book
from fraud_recovery.safety import SENTENCE_MARK, check_reply
from fraud_recovery.tools import (
    POLICY_UNAVAILABLE,
    NoArgs,
    Tool,
    ToolError,
    ToolRegistry,
    default_registry,
    lean_schema,
)

TODAY = date(2027, 1, 4)
FRAUD = date(2027, 1, 3)
OLDER_FRAUD = date(2026, 12, 20)


def new_case(**known) -> Case:
    return Case(today=TODAY, known=known)


def known_case(transaction_date: date = FRAUD, loss: int = 40_000) -> Case:
    return new_case(transaction_date=transaction_date, gross_loss_inr=Decimal(loss))


def run(case: Case, name: str, **arguments):
    """Call a tool through the registry, as the agent loop does."""
    return default_registry().execute(ToolCall(id="c1", name=name, arguments=arguments), case)


def run_ok(case: Case, name: str, **arguments) -> dict:
    result = run(case, name, **arguments)
    assert not result.is_error, result.content
    return json.loads(result.content)


# ------------------------------------------------------------------------------- the registry


def test_tool_names_must_be_unique():
    tool = Tool("x", "x", NoArgs, lambda case, args: "ok")
    with pytest.raises(ValueError, match="duplicate"):
        ToolRegistry([tool, tool])


def test_an_unknown_tool_is_an_error_listing_the_real_ones():
    result = run(new_case(), "send_email")
    assert result.is_error
    assert "Unknown tool 'send_email'" in result.content
    assert "record_facts" in result.content
    assert result.tool_call_id == "c1"


def test_bad_arguments_are_explained():
    result = run(new_case(), "record_facts", gross_loss_inr="a lot")
    assert result.is_error
    assert result.content.startswith("Invalid arguments for record_facts: gross_loss_inr")


def test_arguments_the_adapter_couldnt_read_are_an_error():
    call = ToolCall(id="c1", name="get_case", arguments_error="Expecting value")
    result = default_registry().execute(call, new_case())
    assert result.is_error
    assert "not a valid JSON object (Expecting value)" in result.content


def test_unexpected_arguments_are_refused():
    result = run(known_case(), "get_action_plan", hurry=True)
    assert result.is_error and "hurry" in result.content


def test_a_tool_error_reaches_the_model_word_for_word():
    def refuse(case, args):
        raise ToolError("ask the victim first")

    registry = ToolRegistry([Tool("t", "t", NoArgs, refuse)])
    result = registry.execute(ToolCall(id="c9", name="t"), new_case())
    assert result.is_error and result.content == "ask the victim first"


def test_a_crash_is_logged_but_not_shown_to_the_model(caplog):
    def crash(case, args):
        raise RuntimeError("secret internals")

    registry = ToolRegistry([Tool("t", "t", NoArgs, crash)])
    with caplog.at_level(logging.ERROR):
        result = registry.execute(ToolCall(id="c9", name="t"), new_case())
    assert result.is_error and "internal error" in result.content
    assert "secret internals" not in result.content
    assert "secret internals" in caplog.text


def test_results_are_json_with_readable_rupees():
    result = run(known_case(), "check_compensation")
    assert "₹25,000" in result.content  # not "₹"
    json.loads(result.content)


def test_there_is_no_tool_that_sends_anything():
    # Outward-facing steps go through the approval gate, never straight from the model.
    for name in default_registry().names:
        assert not any(word in name for word in ("send", "email", "submit", "file_"))


# --------------------------------------------------------------------------- the tool schemas


class _Example(BaseModel):
    title: str  # a field that happens to be called "title" must survive
    outcome: BankOutcome


def test_lean_schema_drops_titles_and_inlines_definitions():
    schema = lean_schema(_Example.model_json_schema())
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text
    assert set(schema["properties"]) == {"title", "outcome"}
    assert "title" not in schema and "title" not in schema["properties"]["title"]
    assert schema["properties"]["outcome"]["enum"] == ["full_refund", "partial_refund", "rejected"]


def test_every_tool_has_a_lean_object_schema():
    for spec in default_registry().specs():
        assert spec.input_schema["type"] == "object"
        assert spec.input_schema.get("additionalProperties") is False
        assert "$defs" not in json.dumps(spec.input_schema)
        assert spec.description


# ---------------------------------------------------------------------------------- the tools


def test_get_case_shows_what_is_missing():
    assert run_ok(new_case(), "get_case") == {
        "today": "2027-01-04",
        "facts": {},
        "still_needed": ["transaction_date", "gross_loss_inr"],
        "rules": None,
    }


def test_record_facts_saves_and_names_the_rules():
    case = new_case()
    out = run_ok(case, "record_facts", transaction_date="2027-01-03", gross_loss_inr=40000)
    assert out["saved"] == ["transaction_date", "gross_loss_inr"]
    assert out["still_needed"] == []
    assert out["rules"].startswith("RBI 2026 rules")
    assert case.facts is not None


def test_record_facts_refuses_inconsistent_facts():
    case = known_case()
    result = run(case, "record_facts", reported_to_bank_on="2027-01-01")
    assert result.is_error
    assert result.content.startswith("Nothing was saved:")
    assert "reported_to_bank_on" not in case.known


def test_the_plan_needs_the_required_facts_first():
    result = run(new_case(transaction_date=FRAUD), "get_action_plan")
    assert result.is_error
    assert "Still needed: gross_loss_inr" in result.content
    # Seen live: "Ask the victim" alone made the model re-ask facts the victim had just given.
    assert "already gave them, save them with record_facts" in result.content


def test_the_plan_resolves_citations_and_contacts():
    out = run_ok(known_case(), "get_action_plan")
    actions = out["actions"]
    assert actions[0]["step"] == "report_to_bank" and actions[0]["status"] == "todo"
    assert actions[0]["due"] == "2027-01-07"
    rules = load_rule_book()
    book = load_contact_book()
    for action in actions:
        for citation in action["citations"]:
            assert citation["citation"] == rules.citation(citation["rule_id"])
        for contact in action["contacts"]:
            # Only allowlisted contacts, with their real values, ever reach the model.
            assert book.contact(contact["contact_id"]).value == contact["value"]


def test_compensation_for_a_2027_fraud():
    out = run_ok(known_case(), "check_compensation")
    # The condition comes first: seen live, "eligible" alone read as "you'll get ₹25,000".
    assert next(iter(out)) == "applies_only_if"
    assert "negligence" in out["applies_only_if"]
    assert "gets the full amount back" in out["applies_only_if"]
    assert out["status"] == "possible"
    assert out["estimate"] == "₹25,000"  # 85% of ₹40,000 is more than the ₹25,000 cap
    assert {c["rule_id"] for c in out["citations"]} == {
        "rbi2026.compensation",
        "rbi2026.compensation_period",
        "rbi2026.customer_negligence_liability",
        "rbi2026.zero_liability_bank_negligence",
        "rbi2026.zero_liability_third_party",
        "rbi2026.third_party_breach",
    }
    assert (
        "a payment they didn't authorise was due to a third-party breach" in out["applies_only_if"]
    )  # not "a third-party fraud": a victim threatened into paying would read that as theirs
    # Seen live: "never claimed before" was said but not saved, so it stayed open.
    assert "save it with record_facts" in out["next"]


def test_compensation_without_open_points_has_no_next_hint():
    case = known_case()
    case.record(
        FactsUpdate(
            compensation_claimed_before=False,
            victim_is_individual=True,
            reported_to_bank_on=TODAY,
            reported_to_ncrp_on=TODAY,
        )
    )
    out = run_ok(case, "check_compensation")
    assert out["status"] == "eligible"
    assert "next" not in out


def test_no_compensation_under_the_older_rules():
    result = run(known_case(OLDER_FRAUD), "check_compensation")
    assert result.is_error and "older rules" in result.content


def ids(out: dict) -> list[str]:
    return [item["rule_id"] for item in out["results"]]


def test_search_rules_ranks_title_matches_first():
    assert ids(run_ok(known_case(), "search_rules", query="compensation", limit=2)) == [
        "rbi2026.compensation",
        "rbi2026.compensation_period",
    ]
    found = run_ok(known_case(), "search_rules", query="ombudsman 90 days to file")
    assert ids(found)[0] == "rbios2026.filing_window"


def test_search_rules_keeps_to_the_case_rules():
    older = ids(run_ok(known_case(OLDER_FRAUD), "search_rules", query="zero liability"))
    assert older and not any(rule_id.startswith("rbi2026.") for rule_id in older)
    newer = ids(run_ok(known_case(), "search_rules", query="zero liability"))
    assert newer and not any(rule_id.startswith("rbi2017.") for rule_id in newer)


def test_search_rules_returns_citations_and_can_find_nothing():
    out = run_ok(known_case(), "search_rules", query="police case")
    first = out["results"][0]
    assert first["citation"] == load_rule_book().citation(first["rule_id"])
    assert run_ok(known_case(), "search_rules", query="xyzzy") == {"results": []}


def test_official_contacts_all_or_by_id():
    everything = run_ok(new_case(), "get_official_contacts")["contacts"]
    assert {c["contact_id"] for c in everything} == set(load_contact_book().contacts)
    one = run_ok(new_case(), "get_official_contacts", contact_ids=["ncrp_helpline"])
    assert one["contacts"][0]["value"] == "1930"
    result = run(new_case(), "get_official_contacts", contact_ids=["bank_helpline"])
    assert result.is_error and "Unknown contact ids: bank_helpline" in result.content


def test_record_facts_ignores_nulls_and_forgets_only_on_request():
    case = known_case()
    # Seen live: a model that didn't know the saved facts sent these nulls, which used to delete.
    result = run(case, "record_facts", transaction_date=None, gross_loss_inr=None)
    assert result.is_error and result.content.startswith("Nothing was saved:")
    assert case.facts is not None
    run_ok(case, "record_facts", reported_to_bank_on="2027-01-04")
    out = run_ok(case, "record_facts", forget=["reported_to_bank_on"])
    assert out["forgotten"] == ["reported_to_bank_on"]
    assert "reported_to_bank_on" not in case.known


def test_forget_is_an_enum_of_fact_names_in_the_schema():
    spec = next(s for s in default_registry().specs() if s.name == "record_facts")
    forget = spec.input_schema["properties"]["forget"]
    assert forget["type"] == "array"
    assert "transaction_date" in forget["items"]["enum"]


# ------------------------------------------------------------------------------- the outbox


def replied_case(**more) -> Case:
    """A case where the bank has rejected the claim: the later letters can be written."""
    case = known_case()
    case.record({"reported_to_bank_on": FRAUD, "bank_replied_on": TODAY,
                 "bank_outcome": BankOutcome.REJECTED, **more})  # fmt: skip
    return case


def test_draft_letter_has_code_write_it_and_cant_send():
    case = replied_case()
    out = run_ok(case, "draft_letter", kind="reply_to_bank", story="He said he was from my bank.")
    [draft] = case.outbox
    assert (out["id"], out["status"], out["to"]) == (draft.id, "proposed", None)
    assert draft.story == "He said he was from my bank."
    assert "My reasons: He said he was from my bank." in draft.body
    assert "[why you disagree" not in draft.body
    assert "[your name]" in out["blanks"]
    assert "written from the case file" in out["next"] and "form" not in out


def test_a_second_draft_says_which_one_it_replaces():
    case = replied_case()
    first = run_ok(case, "draft_letter", kind="reply_to_bank")
    second = run_ok(case, "draft_letter", kind="reply_to_bank", story="He called me at home.")
    assert second["replaces"] == [first["id"]]
    again = run_ok(case, "draft_letter", kind="reply_to_bank", story="He called me at home.")
    assert again["id"] == second["id"] and "replaces" not in again  # same text: nothing new
    assert len(case.outbox) == 2


def test_drafting_again_without_a_story_keeps_the_one_given():
    # After new facts, the model calls draft_letter again; what the victim said must not be lost.
    case = replied_case()
    run_ok(case, "draft_letter", kind="reply_to_bank", story="He said he was from my bank.")
    run_ok(case, "record_facts", recovered_inr=5000)
    run_ok(case, "draft_letter", kind="reply_to_bank")
    assert case.outbox[-1].story == "He said he was from my bank."
    assert "My reasons: He said he was from my bank." in case.outbox[-1].body


def test_the_story_kept_is_one_of_the_same_kind():
    case = replied_case()
    run_ok(case, "draft_letter", kind="reply_to_bank", story="He said he was from my bank.")
    run_ok(case, "draft_letter", kind="ombudsman_complaint")
    assert case.outbox[-1].story is None
    assert "He said he was from my bank." not in case.outbox[-1].body


def test_the_ombudsman_complaint_goes_to_rbi_and_warns_of_the_form_questions():
    case = replied_case()
    out = run_ok(case, "draft_letter", kind="ombudsman_complaint")
    assert out["to"] == "crpc@rbi.org.in"
    assert "two questions only they can answer" in out["form"]


def test_draft_letter_says_why_a_letter_cant_be_written_yet():
    case = known_case()
    result = run(case, "draft_letter", kind="reply_to_bank")
    assert result.is_error
    assert result.content.startswith("Nothing was drafted: a reply to the bank comes only after")
    assert case.outbox == []


def test_draft_letter_refuses_a_story_with_the_reasons():
    case = replied_case()
    result = run(case, "draft_letter", kind="reply_to_bank", story="I filed an FIR on 5 Jan.")
    assert result.is_error
    assert result.content.startswith("Nothing was drafted: the story has numbers")
    assert "police complaint" in result.content
    assert case.outbox == []


def test_draft_letter_takes_only_the_later_letters():
    case = replied_case()
    for kind in ("bank_complaint", "send_money"):
        result = run(case, "draft_letter", kind=kind)
        assert result.is_error and "kind" in result.content
    result = run(case, "draft_letter", kind="reply_to_bank", subject="Refund")
    assert result.is_error and "subject" in result.content  # the model can't write any text
    assert case.outbox == []


def test_no_tool_can_approve_or_send():
    names = default_registry().names
    assert {"draft_bank_complaint", "draft_letter"} <= set(names)
    assert "propose_action" not in names
    assert not [n for n in names if any(w in n for w in ("send", "approve", "submit", "email"))]


def test_the_bank_letter_is_written_by_code_even_before_the_date_is_known():
    case = new_case(gross_loss_inr=Decimal(48765))
    out = run_ok(case, "draft_bank_complaint")
    [draft] = case.outbox
    assert (out["id"], out["status"], draft.kind) == (draft.id, "proposed", "bank_complaint")
    assert (draft.subject, draft.body) == bank_complaint(case.known)
    assert "[date of the fraudulent transaction]" in out["blanks"]
    assert "written from the case file, so it says only what was saved" in out["next"]


def test_the_tool_shows_the_model_exactly_what_the_letter_asks_for():
    # Without them, a live model "summarised" requests the letter doesn't make.
    case = new_case(transaction_date=date(2026, 12, 15), gross_loss_inr=Decimal(30000),
                    how_money_left=MoneyLeft.PAID_AFTER_DECEPTION)  # fmt: skip
    case.answer("how_money_left", MoneyLeft.PAID_AFTER_DECEPTION)
    out = run_ok(case, "draft_bank_complaint")
    asks = out["asks"]
    assert len(asks) == 3 and "help recover the money" in asks[-1]
    numbered = [line.split(". ", 1)[1] for line in case.outbox[0].body.splitlines()
                if line[:1].isdigit()]  # fmt: skip
    assert asks == numbered
    assert "asks: only these, as written" in out["next"]


def test_drafting_the_same_letter_again_changes_nothing():
    case = known_case()
    first = run_ok(case, "draft_bank_complaint")
    again = run_ok(case, "draft_bank_complaint")
    assert again["id"] == first["id"] and again["unchanged"] is True
    assert len(case.outbox) == 1


def test_new_facts_give_a_new_letter_that_replaces_the_old():
    case = new_case(gross_loss_inr=Decimal(48765))
    first = run_ok(case, "draft_bank_complaint")
    run_ok(case, "record_facts", transaction_date="2026-12-14")
    second = run_ok(case, "draft_bank_complaint")
    assert second["replaces"] == [first["id"]]
    assert "[date of the fraudulent transaction]" not in second["blanks"]
    assert "14 Dec 2026" in case.outbox[-1].body


def test_how_the_money_left_is_a_fixed_choice_the_model_can_save():
    spec = {s.name: s for s in default_registry().specs()}["record_facts"]
    field = spec.input_schema["properties"]["how_money_left"]
    choices = field["anyOf"][0]["enum"]
    assert field["anyOf"][0]["description"] == "How the money left the victim's account."
    assert choices == [
        "taken_without_victim",
        "credentials_tricked",
        "paid_under_threat",
        "paid_after_deception",
    ]
    assert "if it isn't clear, ask" in field["description"]
    case = known_case()
    assert run_ok(case, "record_facts", how_money_left="paid_after_deception")["saved"] == [
        "how_money_left"
    ]
    result = run(case, "record_facts", how_money_left="phishing")
    assert result.is_error and "how_money_left" in result.content


def test_the_tool_says_what_the_letter_lacks_until_the_victim_confirms():
    case = known_case()
    assert "not_in_it_yet" not in run_ok(case, "draft_bank_complaint")  # nothing read yet
    run_ok(case, "record_facts", how_money_left="paid_after_deception")
    out = run_ok(case, "draft_bank_complaint")
    assert out["unchanged"] is True and out["not_in_it_yet"].startswith("how the money left.")
    assert out["asks"] == bank_complaint_requests(known_case().known)  # those of the real letter
    case.answer("how_money_left", MoneyLeft.PAID_AFTER_DECEPTION)
    out = run_ok(case, "draft_bank_complaint")
    assert "not_in_it_yet" not in out and "replaces" in out
    assert out["asks"] == bank_complaint_requests(case.known)


# ------------------------------------------------------------------ search_bank_policy


class WordEmbedder:
    """No model in tests: every text points the same way, so keywords decide the order."""

    name = "word-embedder"

    def documents(self, texts):
        return unit(np.ones((len(texts), 2)))

    def query(self, text):
        return unit(np.ones(2))


def policy_index(*chunks: Chunk) -> PolicyIndex:
    return build_index(list(chunks), WordEmbedder())


INDUSIND = Chunk(
    "indusind",
    7,
    8,
    "6. Reporting of unauthorised transactions",
    "To report an unauthorised transaction, SMS BLOCK to 5676757, call 1860 267 7777, write "
    "to reachus@indusind.com or visit www.indusind.com. You can also call 1930 or report it on "
    "https://cybercrime.gov.in. The Bank shall provide OTP to the customers for payments.",
)
SBI = Chunk("sbi", 31, 32, "4.6.1 Zero Liability", "Zero liability within three working days.")
FEDERAL = Chunk("federal", 2, 2, "3. Report on 1800 425 1199", "Report at once to the bank.")


@pytest.fixture
def with_index(monkeypatch):
    def use(index: PolicyIndex) -> None:
        monkeypatch.setattr(retrieval, "default_index", lambda: index)

    return use


def test_a_policy_search_returns_the_banks_passages_without_unofficial_contacts(with_index):
    with_index(policy_index(INDUSIND, SBI))
    out = run_ok(known_case(), "search_bank_policy", bank="IndusInd Bank", question="report")
    assert out["found"] is True
    assert out["policy"] == load_policy_book().policies["indusind"].citation
    assert out["checked_on"] == "2026-12-26"
    assert "caution" not in out
    [passage] = out["passages"]
    assert passage["pages"] == "pages 7-8"
    assert passage["section"] == "6. Reporting of unauthorised transactions"
    text = passage["text"]
    for unofficial in ("5676757", "1860 267 7777", "reachus@indusind.com", "www.indusind.com"):
        assert unofficial not in text
    assert "1930" in text and "https://cybercrime.gov.in" in text  # official: kept
    assert "provide OTP" not in text and SENTENCE_MARK in text
    assert check_reply(text) == []  # the agent may quote it
    assert "RBI's rules are the minimum" in out["note"] and "give the page" in out["note"]


def test_a_contact_in_a_heading_is_taken_out_too(with_index):
    with_index(policy_index(FEDERAL))
    out = run_ok(known_case(), "search_bank_policy", bank="Federal Bank", question="report")
    assert out["passages"][0]["section"] == "3. Report on [contact removed]"


def test_a_policy_with_a_caution_says_it(with_index):
    with_index(policy_index(INDUSIND, SBI))
    out = run_ok(known_case(), "search_bank_policy", bank="SBI", question="zero liability")
    assert [p["pages"] for p in out["passages"]] == ["pages 31-32"]
    assert "2021" in out["caution"]


def test_a_bank_without_a_policy_on_file_is_said_so(with_index):
    with_index(policy_index(SBI))
    out = run_ok(known_case(), "search_bank_policy", bank="ICICI Bank", question="late report")
    assert out["found"] is False
    assert "No policy on file for 'ICICI Bank'" in out["note"]
    assert "HDFC Bank" in out["note"] and "official website" in out["note"]
    assert "Don't guess" in out["note"]


def test_a_search_that_is_not_set_up_says_so_and_logs_why(monkeypatch, caplog):
    def missing():
        raise retrieval.SearchUnavailable("no index: run python -m fraud_recovery policies build")

    monkeypatch.setattr(retrieval, "default_index", missing)
    with caplog.at_level(logging.WARNING):
        out = run_ok(known_case(), "search_bank_policy", bank="hdfc", question="late report")
    assert out == {"found": False, "note": POLICY_UNAVAILABLE}
    assert "policies build" in caplog.text


def test_a_bank_missing_from_the_index_is_not_set_up(with_index, caplog):
    with_index(policy_index(SBI))
    with caplog.at_level(logging.WARNING):
        out = run_ok(known_case(), "search_bank_policy", bank="HDFC", question="late report")
    assert out == {"found": False, "note": POLICY_UNAVAILABLE}
    assert "no passages for hdfc" in caplog.text


def test_a_policy_search_returns_five_passages_at_most(with_index):
    many = [Chunk("hdfc", p, p, "", f"late report clause {p}") for p in range(1, 9)]
    with_index(policy_index(*many))
    out = run_ok(known_case(), "search_bank_policy", bank="HDFC", question="late report")
    assert len(out["passages"]) == retrieval.RESULTS == 5


@pytest.mark.parametrize(
    "arguments",
    [{"bank": "x", "question": "late"}, {"bank": "HDFC", "question": "x"}, {"bank": "HDFC"}],
)
def test_a_policy_search_needs_a_bank_and_a_question(arguments):
    result = run(known_case(), "search_bank_policy", **arguments)
    assert result.is_error and "Invalid arguments" in result.content


def test_the_prompt_tells_the_agent_when_to_search_a_banks_policy():
    assert "search_bank_policy" in system_prompt(known_case())
