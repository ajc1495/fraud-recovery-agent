"""The victim's slash commands: they read, approve and mark drafts; the model never sees them."""

import asyncio
from datetime import date

import pytest

from fraud_recovery import cli
from fraud_recovery.agent import Agent
from fraud_recovery.commands import OutboxCommands, blanks, draft_lines
from fraud_recovery.llm import AssistantMessage, FakeLLM, ToolCall
from fraud_recovery.outbox import OutboxStatus, Proposal
from fraud_recovery.store import CaseStore
from fraud_recovery.tools import default_registry

TODAY = date(2027, 1, 4)
BODY = "I was defrauded of Rs 40,000 on 3 Jan 2027. Please reverse the debit within 10 days."


def draft_call(kind="bank_complaint", to=None) -> AssistantMessage:
    arguments = {"kind": kind, "subject": "Unauthorised debit", "body": BODY}
    if to:
        arguments["to_contact_id"] = to
    return AssistantMessage(
        tool_calls=(ToolCall(id="d1", name="propose_action", arguments=arguments),)
    )


class Victim:
    """Plays the victim: types the given lines, and records what the app says and opens."""

    def __init__(self, store: CaseStore, case_id: str, *lines: str) -> None:
        self.lines = iter(lines)
        self.said: list[str] = []
        self.opened: list[str] = []
        self.case, self.history = store.load(case_id, TODAY)
        self.commands = OutboxCommands(
            store, case_id, self.case, self.ask, self.said.append, self.opened.append
        )

    def ask(self, prompt: str) -> str:
        try:
            return next(self.lines)
        except StopIteration:
            raise EOFError from None

    @property
    def text(self) -> str:
        return "\n".join(self.said)


@pytest.fixture
def store(tmp_path):
    store = CaseStore(tmp_path / "cases.db")
    yield store
    store.close()


def with_draft(store, kind="bank_complaint", to=None) -> tuple[str, str]:
    """A saved case whose last turn drafted one message. Returns the case id and the draft id."""
    case_id = store.create_case()
    case, history = store.load(case_id, TODAY)
    llm = FakeLLM([draft_call(kind, to), AssistantMessage(text="Here is a draft.")])
    result = asyncio.run(Agent(llm, default_registry()).run_turn(case, history, "draft it"))
    store.save_turn(case_id, case, result)
    return case_id, case.outbox[0].id


def test_approving_shows_the_full_text_then_needs_a_yes(store):
    case_id, draft_id = with_draft(store)
    victim = Victim(store, case_id, "yes")
    victim.commands(f"/approve {draft_id}")
    assert BODY in victim.text  # the exact text was shown before the question
    assert "To: your bank (use the complaint address on its official website or app)" in victim.text
    assert "Approved. The app doesn't send anything" in victim.text
    assert f"/sent {draft_id}" in victim.text
    assert store.outbox(case_id)[0].status is OutboxStatus.APPROVED
    # The agent's view of the case is refreshed, so its next case file says "approved".
    assert victim.case.outbox[0].status is OutboxStatus.APPROVED


@pytest.mark.parametrize("answer", ["no", "y", "", "yes please"])
def test_anything_but_yes_leaves_the_draft_waiting(store, answer):
    case_id, draft_id = with_draft(store)
    victim = Victim(store, case_id, answer)
    victim.commands(f"/approve {draft_id}")
    assert "Not approved." in victim.text
    assert store.outbox(case_id)[0].status is OutboxStatus.PROPOSED


def test_an_approved_draft_opens_in_the_email_app_and_can_be_marked_sent(store):
    case_id, draft_id = with_draft(store, "ombudsman_complaint", "rbi_crpc_email")
    victim = Victim(store, case_id, "yes")
    victim.commands(f"/open {draft_id}")
    assert victim.opened == []  # not approved yet
    assert f"Not done: draft {draft_id} is proposed" in victim.text
    victim.commands(f"/approve {draft_id}")
    assert "Send it to crpc@rbi.org.in." in victim.text
    victim.commands(f"/open {draft_id}")
    [link] = victim.opened
    assert link.startswith("mailto:crpc@rbi.org.in?subject=Unauthorised%20debit&body=I%20was")
    victim.commands(f"/sent {draft_id}")
    assert store.outbox(case_id)[0].status is OutboxStatus.SENT


def test_a_rejected_draft_cant_be_approved_later(store):
    case_id, draft_id = with_draft(store)
    victim = Victim(store, case_id, "yes")
    victim.commands(f"/reject {draft_id}")
    assert "Tell the agent what to change" in victim.text
    victim.commands(f"/approve {draft_id}")
    assert "Not done: a rejected draft can't become approved." in victim.text
    assert BODY not in victim.text  # refused before showing the text and asking
    assert store.outbox(case_id)[0].status is OutboxStatus.REJECTED


def test_listing_showing_and_mistakes(store):
    case_id, draft_id = with_draft(store)
    victim = Victim(store, case_id)
    victim.commands("/outbox")
    assert f"{draft_id}  waiting for you" in victim.said[0]
    assert "complaint to your bank: Unauthorised debit" in victim.said[0]
    victim.commands(f"/show {draft_id.upper()}")
    assert BODY in victim.text
    victim.commands("/show")
    assert victim.said[-1] == "Not done: give the draft's id, as /outbox lists it."
    victim.commands("/show zzzzzz")
    assert "there is no draft 'zzzzzz'" in victim.said[-1]
    victim.commands("/send zzzzzz")
    assert victim.said[-1].startswith("Unknown command /send.\nCommands")


def test_an_empty_outbox(store):
    victim = Victim(store, store.create_case())
    victim.commands("/outbox")
    assert victim.said == ["No drafts yet. The agent writes one when you need to send something."]


# ---------------------------------------------------------------------- inside the chat


def chat(store, case_id, llm, *lines):
    victim = Victim(store, case_id, *lines)
    agent = Agent(llm, default_registry())
    with asyncio.Runner() as runner:
        cli.chat(
            agent, victim.case, runner, victim.ask, victim.said.append,
            history=victim.history, on_command=victim.commands,
        )  # fmt: skip
    return victim


def test_commands_never_reach_the_model(store):
    case_id = store.create_case()
    llm = FakeLLM([])  # any model call would fail: its script is empty
    victim = chat(store, case_id, llm, "/help", "/outbox", "/approve abc", "exit")
    assert llm.requests == []
    assert "Commands (only the app sees these" in victim.text
    assert victim.said[-1].startswith("\n0 model calls")


def test_without_a_command_handler_slash_lines_are_still_kept_from_the_model(store):
    llm = FakeLLM([])
    said = []
    lines = iter(["/approve abc"])

    def ask(prompt):
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    with asyncio.Runner() as runner:
        cli.chat(Agent(llm, default_registry()), Victim(store, store.create_case()).case,
                 runner, ask, said.append)  # fmt: skip
    assert said[0] == "There are no commands here."
    assert llm.requests == []


def test_the_chat_points_out_a_new_draft(store):
    case_id = store.create_case()
    llm = FakeLLM([draft_call(), AssistantMessage(text="I drafted your complaint.")])
    victim = chat(store, case_id, llm, "please write my complaint")
    draft_id = victim.case.outbox[0].id
    assert f"  [new draft {draft_id}: complaint to your bank. Read it with /show {draft_id}" in (
        victim.text
    )


def test_blanks_are_listed_for_the_victim_to_fill_in():
    body = "I, [your name], hold account [account number]. Signed, [your name]. See [1]."
    assert blanks(body) == ["[your name]", "[account number]", "[1]"]
    draft = Proposal(id="abcdef", kind="bank_complaint", to_contact_id=None,
                     subject="Refund for [date]", body=body)  # fmt: skip
    assert draft_lines(draft)[-1] == (
        "Fill these in your email app before sending: [date], [your name], [account number], [1]"
    )
    assert not blanks(BODY)


def test_the_approve_question_asks_the_victim_to_check_every_sentence(store):
    case_id, draft_id = with_draft(store)
    asked = []
    victim = Victim(store, case_id)
    victim.commands.ask = lambda prompt: asked.append(prompt) or "no"
    victim.commands(f"/approve {draft_id}")
    assert asked == [
        "You send this under your name, so check that every sentence is true.\n"
        "Approve exactly this text? Type yes to approve: "
    ]
