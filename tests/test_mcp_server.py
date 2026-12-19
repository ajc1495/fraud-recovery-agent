"""The MCP server: every tool and resource through a real MCP client.

`Client(server)` connects in-process, over the full protocol (JSON-RPC messages, schema
validation, errors), so these tests see exactly what Claude Desktop or any other client sees.
One test also starts the server as a separate process over stdio, the way a client launches it.

The main property is parity: for the same facts, the server gives exactly what our own agent's
tools give, so the two can never disagree about a date or a rule.
"""

import asyncio
import json
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pytest
from mcp import Client, StdioServerParameters
from mcp.shared.exceptions import MCPError
from pydantic_core import to_jsonable_python

from fraud_recovery import mcp_server
from fraud_recovery import tools as agent_tools
from fraud_recovery.case import Case
from fraud_recovery.contacts import load_contact_book
from fraud_recovery.letters import bank_complaint, bank_complaint_requests
from fraud_recovery.planner import urgent_actions
from fraud_recovery.rules import load_rule_book

TODAY = date(2027, 1, 4)
FRAUD = {"transaction_date": "2027-01-03", "gross_loss_inr": 40_000}
OLDER_FRAUD = {"transaction_date": "2026-12-03", "gross_loss_inr": 40_000}
TOOLS = {"plan_case", "check_compensation", "search_rules", "get_official_contacts"}
TOOLS |= {"draft_bank_complaint"}


def session(steps):
    """Run `steps(client)` against the server, in-process."""

    async def go():
        async with Client(mcp_server.server) as client:
            return await steps(client)

    return asyncio.run(go())


def call(name: str, **arguments: Any):
    return session(lambda client: client.call_tool(name, arguments))


def ok(name: str, **arguments: Any) -> dict[str, Any]:
    result = call(name, **arguments)
    assert not result.is_error, result.content[0].text
    # The same answer comes as structured content and as JSON text, for older clients.
    assert json.loads(result.content[0].text) == result.structured_content
    return result.structured_content


def error(name: str, **arguments: Any) -> str:
    result = call(name, **arguments)
    assert result.is_error
    return result.content[0].text


def agent_case(facts: dict[str, Any], today: date = TODAY) -> Case:
    """The same facts, saved the way our agent saves them."""
    case = Case(today=today)
    case.record(facts)
    return case


def agent(tool, case: Case, args=None) -> dict[str, Any]:
    return to_jsonable_python(tool(case, args or agent_tools.NoArgs()))


# ------------------------------------------------------------------ the tool list


def test_the_server_offers_the_five_tools_all_read_only():
    listed = session(lambda client: client.list_tools()).tools
    assert {tool.name for tool in listed} == TOOLS
    for tool in listed:
        assert tool.description, tool.name
        hints = tool.annotations
        assert hints.read_only_hint is True, tool.name
        assert hints.destructive_hint is False, tool.name
        assert hints.idempotent_hint is True, tool.name
        assert hints.open_world_hint is False, tool.name


def test_the_facts_schema_is_the_agents_without_forget():
    listed = session(lambda client: client.list_tools()).tools
    plan = next(tool for tool in listed if tool.name == "plan_case")
    schema = plan.input_schema
    assert schema["required"] == ["facts"]
    facts = schema["$defs"]["FactFields"]
    assert facts["additionalProperties"] is False
    assert "forget" not in facts["properties"]  # nothing is stored, so nothing to delete
    assert {"transaction_date", "gross_loss_inr", "how_money_left"} <= facts["properties"].keys()


def test_the_instructions_set_the_ground_rules():
    text = mcp_server.INSTRUCTIONS
    assert "never work out a deadline" in text
    assert "OTP" in text and "not legal advice" in text
    assert "nothing is stored" in text


# ------------------------------------------------------------------ plan_case


@pytest.mark.parametrize(
    "facts",
    [
        FRAUD,
        OLDER_FRAUD,
        FRAUD | {"how_money_left": "credentials_tricked", "reported_to_bank_on": "2027-01-03"},
        # Several days across 1 Jan 2027, so both sets of rules are in play.
        {"transaction_date": "2026-12-30", "last_transaction_date": "2027-01-02"}
        | {"gross_loss_inr": 60_000},
    ],
)
def test_the_plan_is_exactly_the_agents_plan(facts):
    assert ok("plan_case", facts=facts, today=TODAY.isoformat()) == agent(
        agent_tools.get_action_plan, agent_case(facts)
    )


def test_the_plan_has_dates_rules_and_contacts():
    out = ok("plan_case", facts=FRAUD, today="2027-01-04")
    assert out["today"] == "2027-01-04"
    assert out["rules"].startswith("RBI 2026 rules")
    bank = out["actions"][0]
    assert bank["step"] == "report_to_bank" and bank["status"] == "todo"
    assert "Report by 7 Jan 2027" in bank["detail"]
    assert bank["citations"] and all(c["citation"] for c in bank["citations"])
    contacts = load_contact_book().contacts
    for action in out["actions"]:
        for contact in action["contacts"]:
            assert contact["contact_id"] in contacts


def test_without_the_date_or_amount_it_gives_what_is_urgent_anyway():
    out = ok("plan_case", facts={"how_money_left": "taken_without_victim"}, today="2027-01-04")
    assert out["still_needed"] == ["transaction_date", "gross_loss_inr"]
    expected = urgent_actions({"how_money_left": "taken_without_victim"})
    assert out["urgent"] == to_jsonable_python([agent_tools.action_json(a) for a in expected])
    assert out["urgent"], "the victim must be told to report now even without a date"
    assert "actions" not in out


def test_no_facts_at_all_still_gives_the_urgent_steps():
    out = ok("plan_case", facts={}, today="2027-01-04")
    assert out["still_needed"] == ["transaction_date", "gross_loss_inr"]
    assert out["urgent"]


def test_the_urgent_steps_leave_out_what_the_victim_has_done():
    facts = {"reported_to_bank_on": "2027-01-03"}
    out = ok("plan_case", facts=facts, today="2027-01-04")
    assert [a["step"] for a in out["urgent"]] == ["report_to_ncrp"]
    assert out["still_needed"] == ["transaction_date", "gross_loss_inr"]


def test_facts_that_dont_fit_are_refused_with_the_reason():
    text = error(
        "plan_case",
        facts=FRAUD | {"reported_to_bank_on": "2027-01-01"},
        today="2027-01-04",
    )
    assert "These facts were refused" in text
    assert "reported_to_bank_on is before the transaction date" in text
    assert "Check them with the victim" in text


def test_a_date_after_today_is_refused():
    text = error("plan_case", facts=FRAUD, today="2027-01-02")
    assert "transaction_date (2027-01-03) is after today (2027-01-02)" in text


@pytest.mark.parametrize(
    "facts",
    [
        FRAUD | {"gross_loss_inr": -5},
        FRAUD | {"otp": "123456"},  # no field can carry a secret: unknown fields are refused
        FRAUD | {"forget": ["transaction_date"]},
        {"transaction_date": "2027-13-03"},
        FRAUD | {"how_money_left": "lost_it"},
    ],
)
def test_invalid_facts_are_refused_by_the_schema(facts):
    assert "validation error" in error("plan_case", facts=facts, today="2027-01-04")


def test_without_today_it_uses_todays_date_in_india(monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            # 20:00 UTC on 3 Jan is 01:30 on 4 Jan in India.
            return datetime(2027, 1, 3, 20, 0, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(mcp_server, "datetime", Clock)
    assert ok("plan_case", facts=FRAUD)["today"] == "2027-01-04"
    # In UTC it is still 3 Jan, so a fraud on 4 Jan would wrongly be refused as "after today".
    ok("plan_case", facts=FRAUD | {"transaction_date": "2027-01-04"})


# ------------------------------------------------------------------ check_compensation


@pytest.mark.parametrize(
    "facts",
    [
        FRAUD,
        FRAUD | {"how_money_left": "credentials_tricked", "victim_is_individual": True},
        FRAUD | {"gross_loss_inr": 80_000},
    ],
)
def test_compensation_matches_the_agents_answer(facts):
    out = ok("check_compensation", facts=facts, today="2027-01-04")
    expected = agent(agent_tools.check_compensation, agent_case(facts))
    if "next" in expected:
        assert "add it to facts" in out.pop("next")
        expected.pop("next")
    assert out == expected


def test_compensation_puts_the_condition_first():
    out = ok("check_compensation", facts=FRAUD, today="2027-01-04")
    assert list(out)[0] == "applies_only_if"
    assert out["note"] == "The bank makes the final decision."


def test_compensation_without_the_amount_says_what_to_ask():
    text = error("check_compensation", facts={"transaction_date": "2027-01-03"}, today="2027-01-04")
    assert "Still needed: gross_loss_inr" in text
    assert "Ask the victim, then call again with them in facts" in text


def test_compensation_is_refused_for_older_rules_cases():
    text = error("check_compensation", facts=OLDER_FRAUD, today="2027-01-04")
    assert "only frauds on or after 1 Jan 2027" in text


# ------------------------------------------------------------------ search_rules


def test_search_matches_the_agents_search():
    case = Case(today=TODAY, known={"transaction_date": date(2027, 1, 3)})
    args = agent_tools.SearchRulesArgs(query="bank deadline", limit=3)
    expected = agent(agent_tools.search_rules, case, args)
    out = ok("search_rules", query="bank deadline", limit=3, transaction_date="2027-01-03")
    assert out == expected and out["results"]


@pytest.mark.parametrize(("when", "other"), [("2027-01-03", "rbi2017"), ("2026-12-03", "rbi2026")])
def test_search_with_a_date_keeps_to_the_rules_for_that_date(when, other):
    out = ok("search_rules", query="bank report deadline days", limit=10, transaction_date=when)
    assert out["results"]
    assert not [r for r in out["results"] if r["rule_id"].startswith(other)]


def test_search_without_a_date_covers_both_sets_of_rules():
    out = ok("search_rules", query="bank report deadline days", limit=10)
    prefixes = {r["rule_id"].split(".")[0] for r in out["results"]}
    assert {"rbi2017", "rbi2026"} <= prefixes


def test_search_with_no_match_is_empty_not_an_error():
    assert ok("search_rules", query="zzzz qqqq") == {"results": []}


@pytest.mark.parametrize("arguments", [{"query": "x"}, {"query": "bank", "limit": 50}])
def test_search_arguments_are_checked(arguments):
    assert "validation error" in error("search_rules", **arguments)


# ------------------------------------------------------------------ get_official_contacts


def test_contacts_are_the_verified_ones():
    book = load_contact_book()
    out = ok("get_official_contacts")
    assert [c["contact_id"] for c in out["contacts"]] == list(book.contacts)
    assert {c["value"] for c in out["contacts"]} == {c.value for c in book.contacts.values()}


def test_contacts_by_id():
    out = ok("get_official_contacts", contact_ids=["ncrp_helpline"])
    assert [c["value"] for c in out["contacts"]] == ["1930"]


def test_an_unknown_contact_is_an_error_listing_the_real_ones():
    text = error("get_official_contacts", contact_ids=["bank_helpline"])
    assert "Unknown contact ids: bank_helpline" in text and "ncrp_helpline" in text


# ------------------------------------------------------------------ draft_bank_complaint


def test_the_letter_is_the_one_our_code_writes():
    facts = FRAUD | {"reported_to_bank_on": "2027-01-03", "bank_complaint_number": "CMP123"}
    out = ok("draft_bank_complaint", facts=facts, today="2027-01-04")
    known = agent_case(facts).known
    assert (out["subject"], out["body"]) == bank_complaint(known)
    assert out["asks"] == bank_complaint_requests(known)
    assert "CMP123" in out["body"]
    assert "[your name]" in out["blanks"]
    assert "send it" in out["next"] and "official" in out["next"]


def test_a_letter_with_no_facts_is_all_blanks_not_guesses():
    out = ok("draft_bank_complaint", facts={}, today="2027-01-04")
    assert "₹" not in out["body"]
    assert "[your bank's name]" in out["blanks"]


def test_a_letter_with_facts_that_dont_fit_is_refused():
    text = error(
        "draft_bank_complaint",
        facts=FRAUD | {"reported_to_bank_on": "2027-01-01"},
        today="2027-01-04",
    )
    assert "These facts were refused" in text


# ------------------------------------------------------------------ no agent-only words


@pytest.mark.parametrize(
    "facts",
    [
        {},
        {"transaction_date": "2027-01-03"},
        FRAUD,
        OLDER_FRAUD,
        FRAUD | {"how_money_left": "credentials_tricked"},
        FRAUD | {"how_money_left": "paid_after_deception", "reported_to_bank_on": "2027-01-03"},
    ],
)
def test_nothing_names_a_tool_this_server_doesnt_have(facts):
    """Our agent's texts name its own tools (record_facts, ...). Over MCP those don't exist."""
    agent_only = {tool.name for tool in agent_tools.default_tools()} - TOOLS

    def everything(client):
        async def steps():
            out = []
            for name in ("plan_case", "check_compensation", "draft_bank_complaint"):
                result = await client.call_tool(name, {"facts": facts, "today": "2027-01-04"})
                out.append(result.content[0].text)
            return out

        return steps()

    for text in session(everything):
        for name in agent_only:
            assert name not in text, name


# ------------------------------------------------------------------ resources


def test_the_resources_are_listed():
    listed = session(lambda client: client.list_resources()).resources
    assert {str(r.uri) for r in listed} == {"rules://cards", "contacts://official"}
    templates = session(lambda client: client.list_resource_templates()).resource_templates
    assert [t.uri_template for t in templates] == ["rules://cards/{rule_id}"]


def read(uri: str) -> Any:
    result = session(lambda client: client.read_resource(uri))
    return json.loads(result.contents[0].text)


def test_the_rule_card_list_has_every_card_with_its_citation():
    book = load_rule_book()
    cards = read("rules://cards")
    assert [c["id"] for c in cards] == list(book.cards)
    assert all(c["citation"] == book.citation(c["id"]) for c in cards)


def test_one_rule_card_in_full():
    book = load_rule_book()
    card = read("rules://cards/rbi2026.compensation")
    assert card["quote"] == book.card("rbi2026.compensation").quote
    assert card["citation"] == book.citation("rbi2026.compensation")
    assert card["source_url"].startswith("https://")
    assert card["verified_on"]


def test_an_unknown_rule_card_is_an_error():
    async def steps(client):
        with pytest.raises(MCPError, match="unknown rule card: nope"):
            await client.read_resource("rules://cards/nope")

    session(steps)


def test_the_contacts_resource_matches_the_tool():
    assert read("contacts://official") == ok("get_official_contacts")


# ------------------------------------------------------------------ over stdio


def test_the_server_runs_over_stdio_as_a_separate_process():
    """How Claude Desktop or Claude Code start it: a subprocess talking JSON-RPC on stdin/stdout.

    Anything else printed to stdout would corrupt the protocol, so this also checks that
    nothing does.
    """
    params = StdioServerParameters(command=sys.executable, args=["-m", "fraud_recovery.mcp_server"])

    async def go():
        async with Client(params) as client:
            listed = await client.list_tools()
            result = await client.call_tool("plan_case", {"facts": FRAUD, "today": "2027-01-04"})
            return listed, result

    listed, result = asyncio.run(go())
    assert {tool.name for tool in listed.tools} == TOOLS
    assert not result.is_error
    assert result.structured_content["actions"][0]["step"] == "report_to_bank"


def test_amounts_come_back_as_exact_strings():
    """Money is never a float, and the estimate is rounded down: never a paisa more than 85%."""
    facts = FRAUD | {"gross_loss_inr": "24999.35"}
    out = ok("check_compensation", facts=facts, today="2027-01-04")
    assert out["estimate"] == "₹21,249.44"  # 85% is ₹21,249.4475
    case = agent_case(FRAUD | {"gross_loss_inr": Decimal("24999.35")})
    assert out["estimate"] == agent(agent_tools.check_compensation, case)["estimate"]


def test_the_client_is_told_to_check_how_the_money_left():
    facts = FRAUD | {"how_money_left": "paid_under_threat"}
    out = ok("draft_bank_complaint", facts=facts, today="2027-01-04")
    sentence = "I made this payment myself, under threat from a third party."
    assert sentence in out["body"] and f'"{sentence}"' in out["check_first"]
    without = {k: v for k, v in facts.items() if k != "how_money_left"}
    assert ok("draft_bank_complaint", facts=without, today="2027-01-04")["check_first"] is None
