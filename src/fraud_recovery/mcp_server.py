"""An MCP server for the deterministic core: the rules, the deadlines, the plan and the letter.

MCP (the Model Context Protocol) is a standard way for AI apps to use tools. With this server,
any MCP client (Claude Desktop, Claude Code, another agent) can work out a fraud victim's
checklist with exact dates and verified citations, check the compensation scheme, search the
rule cards, look up official contacts and write the bank complaint, all from the same code our
own agent uses. Nothing here calls a model.

Design (agreed 2026-12-19):
- **Stateless.** The facts come with every call; nothing is stored. So there are no cases, no
  drafts and no outbox here, and no tool that sends anything: the approval gate stays in our app.
- **Read-only tools** (annotated as such), each a thin wrapper over the agent's tools, so both
  give the same answers. The facts go through `Case.record`, with the same checks as when our
  agent saves them; a refusal comes back as a tool error the client's model can act on.
- **Resources:** the rule cards and the official contacts, for clients that read rather than call.
- **stdio transport** for local clients; streamable HTTP can come with deployment (M5).

Run it: `python -m fraud_recovery.mcp_server` (or the `fraud-recovery-mcp` command).
"""

import json
from datetime import UTC, date, datetime
from importlib.metadata import version
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp_types import ToolAnnotations
from pydantic import Field, ValidationError
from pydantic_core import to_jsonable_python

from fraud_recovery import tools as agent_tools
from fraud_recovery.case import Case, FactFields, FactsRejected
from fraud_recovery.case_file import rules_label
from fraud_recovery.letters import bank_complaint, bank_complaint_requests, how_sentence
from fraud_recovery.outbox import blanks
from fraud_recovery.planner import plan_actions, urgent_actions
from fraud_recovery.regime import to_ist_date
from fraud_recovery.rules import load_rule_book

INSTRUCTIONS = """\
Tools for helping a victim of a digital banking fraud in India (UPI, card or net banking) under \
RBI's rules. Everything here is computed by code from verified rule cards: use its dates, steps, \
citations and contacts exactly as returned, and never work out a deadline or give a phone number, \
website or email yourself. Pass the facts the victim told you with every call; nothing is stored. \
Never ask for or accept an OTP, PIN, CVV, password or full card number. This is assistance, not \
legal advice, and the bank makes the final decision."""

server = MCPServer(
    name="fraud-recovery",
    title="Fraud recovery (India)",
    instructions=INSTRUCTIONS,
    version=version("fraud-recovery-agent"),
)

# Hints for clients: nothing here changes anything, and the same input gives the same answer.
READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)

Today = Annotated[
    date | None,
    Field(description="Today's date in India (YYYY-MM-DD); leave it out to use the current date"),
]


def _today() -> date:
    """Today's date in India, wherever the server runs."""
    return to_ist_date(datetime.now(UTC))


def _case(facts: FactFields | None, today: date | None) -> Case:
    """A case built from the given facts, with the same checks as when our agent saves them."""
    case = Case(today=today or _today())
    known = facts.model_dump(exclude_none=True) if facts is not None else {}
    if known:
        try:
            case.record(known)
        except FactsRejected as exc:
            raise _refused(exc) from None
    return case


def _refused(reason: object) -> ToolError:
    return ToolError(f"These facts were refused: {reason}. Check them with the victim.")


def _json(value: object) -> dict[str, Any]:
    """Dates as "2027-01-03", amounts as "40000", enums as their values."""
    return to_jsonable_python(value)


def _run(tool: Any, case: Case, args: object) -> dict[str, Any]:
    try:
        return _json(tool(case, args))
    except agent_tools.ToolError as exc:
        raise ToolError(str(exc)) from None


@server.tool(annotations=READ_ONLY)
def plan_case(facts: FactFields, today: Today = None) -> dict[str, Any]:
    """The victim's checklist, most urgent first: each step's status, exact dates, the RBI rules
    it relies on (with citations) and the official contacts to use. With transaction_date and
    gross_loss_inr it gives the dated plan; without them, the steps that are urgent anyway."""
    case = _case(facts, today)
    if case.facts is None:
        return _json(
            {
                "today": case.today,
                "still_needed": case.missing(),
                "urgent": [agent_tools.action_json(a) for a in urgent_actions(case.known)],
            }
        )
    # No ValueError to catch: the planner refuses only dates after today, and `_case` has
    # already refused those (Case.record checks every date against today).
    actions = plan_actions(case.facts, case.today)
    return _json(
        {
            "today": case.today,
            "rules": rules_label(case.regime),
            "actions": [agent_tools.action_json(a) for a in actions],
        }
    )


@server.tool(annotations=READ_ONLY)
def check_compensation(facts: FactFields, today: Today = None) -> dict[str, Any]:
    """Whether the victim may get RBI's one-time compensation (frauds on or after 1 Jan 2027;
    only if the bank finds the victim negligent), the estimated amount, and what is still
    needed to qualify. Needs transaction_date and gross_loss_inr."""
    case = _case(facts, today)
    # The agent tool's texts name the agent's own tools (record_facts), which a client of this
    # server doesn't have, so the two texts that do are replaced here.
    if missing := case.missing():
        raise ToolError(
            f"Not enough facts yet. Still needed: {', '.join(missing)}. "
            "Ask the victim, then call again with them in facts."
        )
    out = _run(agent_tools.check_compensation, case, agent_tools.NoArgs())
    if "next" in out:
        out["next"] = (
            "If the victim already told you any of these, add it to facts and call "
            "check_compensation again; otherwise ask the victim or tell them what to do."
        )
    return out


@server.tool(annotations=READ_ONLY)
def search_rules(
    query: Annotated[
        str,
        Field(min_length=2, max_length=200, description="Plain words, e.g. 'bank deadline'"),
    ],
    limit: Annotated[int, Field(ge=1, le=10)] = 5,
    transaction_date: Annotated[
        date | None,
        Field(description="The fraud's date (YYYY-MM-DD), to search only the rules that apply"),
    ] = None,
) -> dict[str, Any]:
    """Search the verified RBI rule cards. Cite the citation text each result gives."""
    known = {"transaction_date": transaction_date} if transaction_date is not None else {}
    case = Case(today=_today(), known=known)
    try:
        args = agent_tools.SearchRulesArgs(query=query, limit=limit)
    except ValidationError as exc:
        raise ToolError(f"Invalid arguments: {exc.errors()[0]['msg']}") from None
    return _run(agent_tools.search_rules, case, args)


@server.tool(annotations=READ_ONLY)
def get_official_contacts(
    contact_ids: Annotated[
        list[str] | None,
        Field(description="Ids from a plan's contacts; leave out to list every contact"),
    ] = None,
) -> dict[str, Any]:
    """Verified official phone numbers, websites, emails and addresses. Never give the victim a
    contact that this server didn't return."""
    args = agent_tools.ContactArgs(contact_ids=contact_ids)
    return _run(agent_tools.get_official_contacts, Case(today=_today()), args)


@server.tool(annotations=READ_ONLY)
def draft_bank_complaint(facts: FactFields, today: Today = None) -> dict[str, Any]:
    """The written complaint to the victim's bank, written by code from the facts given: the
    rules that apply to the fraud's date are cited, and anything not given is a [blank] for the
    victim to fill in. Nothing is sent: the victim sends it themselves."""
    case = _case(facts, today)
    subject, body = bank_complaint(case.known)
    # Our app asks the victim itself (confirm.py). Here only the client can, so it is told to.
    says_how = how_sentence(case.known)
    check = f'Read this line to the victim and ask if it is true: "{says_how}" It decides their '
    check += "rights. If it isn't true, correct how_money_left and write the letter again."
    return _json(
        {
            "check_first": None if says_how is None else check,
            "subject": subject,
            "body": body,
            "asks": bank_complaint_requests(case.known),
            "blanks": blanks(f"{subject}\n{body}"),
            "next": (
                "Show the victim the letter. They fill in the blanks and send it to the complaint "
                "email or form on their bank's official website or app; reporting on the bank's "
                "24x7 helpline or app is still the fastest."
            ),
        }
    )


# ------------------------------------------------------------------ resources


@server.resource("rules://cards", mime_type="application/json")
def rule_cards() -> str:
    """Every verified rule card: id, title, which rules it belongs to, and its citation."""
    book = load_rule_book()
    cards = [
        {"id": c.id, "title": c.title, "regime": c.regime, "citation": book.citation(c.id)}
        for c in book.cards.values()
    ]
    return json.dumps(_json(cards), ensure_ascii=False)


@server.resource("rules://cards/{rule_id}", mime_type="application/json")
def rule_card(rule_id: str) -> str:
    """One rule card in full: summary, quote, citation, source and the date it was verified."""
    book = load_rule_book()
    if rule_id not in book.cards:
        raise ResourceError(f"unknown rule card: {rule_id}")
    card = book.card(rule_id)
    source = book.sources[card.source]
    out = card.model_dump() | {
        "citation": book.citation(rule_id),
        "source_title": source.title,
        "source_url": str(source.url),
    }
    return json.dumps(_json(out), ensure_ascii=False)


@server.resource("contacts://official", mime_type="application/json")
def official_contacts() -> str:
    """The official contacts: the only phone numbers, websites and emails to give a victim."""
    out = agent_tools.get_official_contacts(Case(today=_today()), agent_tools.ContactArgs())
    return json.dumps(_json(out), ensure_ascii=False)


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
