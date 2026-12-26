"""The victim's slash commands: they read, approve and mark drafts; the model never sees them."""

import asyncio
from datetime import date

import pytest

from fraud_recovery import cli
from fraud_recovery.agent import Agent
from fraud_recovery.case import CONFIRM_FIRST
from fraud_recovery.commands import FACT_LABELS, OutboxCommands, blanks, draft_lines
from fraud_recovery.deadlines import CaseFacts
from fraud_recovery.llm import AssistantMessage, FakeLLM, ToolCall
from fraud_recovery.outbox import OutboxStatus, Proposal
from fraud_recovery.store import CaseStore
from fraud_recovery.tools import default_registry

TODAY = date(2027, 1, 4)
# The bank rejected the claim today, so every later letter can be written.
REPLIED = {
    "transaction_date": "2027-01-03",
    "gross_loss_inr": 40000,
    "reported_to_bank_on": "2027-01-03",
    "bank_replied_on": "2027-01-04",
    "bank_outcome": "rejected",
}


def draft_call(kind="reply_to_bank") -> AssistantMessage:
    """The model saves the bank's reply and has code write a letter."""
    return AssistantMessage(
        tool_calls=(
            ToolCall(id="f1", name="record_facts", arguments=REPLIED),
            ToolCall(id="d1", name="draft_letter", arguments={"kind": kind}),
        )
    )


def body(store, case_id) -> str:
    return store.outbox(case_id)[0].body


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


def with_draft(store, kind="reply_to_bank") -> tuple[str, str]:
    """A saved case whose last turn drafted one message. Returns the case id and the draft id."""
    case_id = store.create_case()
    case, history = store.load(case_id, TODAY)
    llm = FakeLLM([draft_call(kind), AssistantMessage(text="Here is a draft.")])
    result = asyncio.run(Agent(llm, default_registry()).run_turn(case, history, "draft it"))
    store.save_turn(case_id, case, result)
    return case_id, case.outbox[0].id


def test_approving_shows_the_full_text_then_needs_a_yes(store):
    case_id, draft_id = with_draft(store)
    victim = Victim(store, case_id, "yes")
    victim.commands(f"/approve {draft_id}")
    assert body(store, case_id) in victim.text  # the exact text was shown before the question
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
    case_id, draft_id = with_draft(store)
    victim = Victim(store, case_id, "yes")
    victim.commands(f"/open {draft_id}")
    assert victim.opened == []  # not approved yet
    assert f"Not done: draft {draft_id} is proposed" in victim.text
    # A short text, so the link can carry all of it (approved in the store: code didn't write it).
    short = store.outbox(case_id)[0].model_copy(update={"body": "Please reverse the ₹40,000."})
    store._db.execute(
        "UPDATE actions SET body = ?, content_sha256 = ?", (short.body, short.content_hash)
    )
    store.decide(case_id, draft_id, OutboxStatus.APPROVED, approved_hash=short.content_hash)
    victim.commands(f"/open {draft_id}")
    [link] = victim.opened
    assert link.startswith("mailto:?subject=Reply%20to%20your%20decision") and "body=Please" in link
    assert victim.said[-1] == "Opened your email app. Check the text before you send it."
    victim.commands(f"/sent {draft_id}")
    assert store.outbox(case_id)[0].status is OutboxStatus.SENT


def test_a_long_letter_opens_with_its_text_saved_to_a_file(store, tmp_path):
    case_id, draft_id = with_draft(store, "ombudsman_complaint")
    victim = Victim(store, case_id, "no", "no", "yes")
    victim.commands(f"/approve {draft_id}")
    assert (
        f"Send it to crpc@rbi.org.in. /open {draft_id} opens your email app with the address and "
        "subject; the text is too long to go with them, so the app saves it for you to copy in. "
        f"After sending, type /sent {draft_id}."
    ) in victim.said
    victim.commands(f"/open {draft_id}")
    [link] = victim.opened
    assert link.startswith("mailto:crpc@rbi.org.in?subject=Complaint%20to%20the%20RBI%20Ombudsman")
    assert "body=" not in link  # cut short by the email app, it would lose the end of the form
    path = tmp_path / "letters" / f"{case_id}-{draft_id}.txt"  # next to the database
    assert f"from this file: {path}" in victim.said[-1]
    text = path.read_text(encoding="utf-8")
    assert text.startswith("To: crpc@rbi.org.in\nSubject: Complaint to the RBI Ombudsman")
    assert body(store, case_id) in text


def test_the_ombudsman_form_questions_come_before_the_approval(store):
    case_id, draft_id = with_draft(store, "ombudsman_complaint")
    victim = Victim(store, case_id, "no", "no", "no")
    victim.commands(f"/approve {draft_id}")
    assert "Two questions from RBI's complaint form, which only you can answer." in victim.text
    assert "(A police complaint or FIR doesn't count.)" in victim.text
    assert "Have you already complained to the RBI Ombudsman about this?" in victim.text
    assert victim.said[-1] == "Not approved. Tell the agent what to change, or /approve it later."


@pytest.mark.parametrize("answers", [("yes",), ("no", "haan")])
def test_a_yes_to_a_form_question_rejects_the_ombudsman_complaint(store, answers):
    case_id, draft_id = with_draft(store, "ombudsman_complaint")
    victim = Victim(store, case_id, *answers, "yes")
    message = victim.commands(f"/approve {draft_id}")
    assert "the Ombudsman can't take this complaint, so I didn't approve it" in victim.text
    assert body(store, case_id) not in victim.text
    assert store.outbox(case_id)[0].status is OutboxStatus.REJECTED
    assert message.startswith("I told the app that ")
    assert message.endswith("so it didn't approve the Ombudsman complaint. What can I do now?")
    if len(answers) == 2:
        assert "I have already complained to the RBI Ombudsman about it" in message


def test_another_answer_to_a_form_question_leaves_the_draft_waiting(store):
    case_id, draft_id = with_draft(store, "ombudsman_complaint")
    victim = Victim(store, case_id, "what is a tribunal?")
    assert victim.commands(f"/approve {draft_id}") == "what is a tribunal?"
    assert (
        victim.said[-1] == "Not approved: answer yes or no first. You can /approve it again later."
    )
    assert store.outbox(case_id)[0].status is OutboxStatus.PROPOSED


def test_a_draft_the_facts_have_moved_on_from_cant_be_approved(store):
    case_id, draft_id = with_draft(store)
    victim = Victim(store, case_id, "yes")
    victim.case.record({"gross_loss_inr": 45000})  # saved by a later turn
    victim.commands(f"/approve {draft_id}")
    assert victim.said[-1] == (
        f"Not approved: draft {draft_id} was written before your case changed, so it may be "
        "wrong now. Ask the agent to write it again."
    )
    assert store.outbox(case_id)[0].status is OutboxStatus.PROPOSED


def test_a_rejected_draft_cant_be_approved_later(store):
    case_id, draft_id = with_draft(store)
    victim = Victim(store, case_id, "yes")
    victim.commands(f"/reject {draft_id}")
    assert "Tell the agent what to change" in victim.text
    victim.commands(f"/approve {draft_id}")
    assert "Not done: a rejected draft can't become approved." in victim.text
    assert body(store, case_id) not in victim.text  # refused before showing it and asking
    assert store.outbox(case_id)[0].status is OutboxStatus.REJECTED


def test_listing_showing_and_mistakes(store):
    case_id, draft_id = with_draft(store)
    victim = Victim(store, case_id)
    victim.commands("/outbox")
    assert f"{draft_id}  waiting for you" in victim.said[0]
    assert "reply to your bank: Reply to your decision on my complaint" in victim.said[0]
    victim.commands(f"/show {draft_id.upper()}")
    assert body(store, case_id) in victim.text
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
            on_turn=lambda result: store.save_turn(case_id, victim.case, result),
            on_check=victim.commands.check_how,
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
    assert f"  [new draft {draft_id}: reply to your bank. Read it with /show {draft_id}" in (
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
    assert not blanks("No blanks here, and [] isn't one.")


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


# ------------------------------------------------------------------ how the money left

THREAT = "I made the payment myself, because someone threatened me."
TRICKED = "Someone else took the money, with a code, PIN or password I was tricked into giving."


def save_call(**facts) -> AssistantMessage:
    return AssistantMessage(tool_calls=(ToolCall(id="s1", name="record_facts", arguments=facts),))


LETTER_CALL = AssistantMessage(
    tool_calls=(ToolCall(id="l1", name="draft_bank_complaint", arguments={}),)
)


def with_reading(store, *calls, how="paid_under_threat") -> str:
    """A saved case in which the model read how the money left, and then made these calls."""
    case_id = store.create_case()
    case, history = store.load(case_id, TODAY)
    facts = {"transaction_date": "2027-01-03", "gross_loss_inr": 15000}
    if how is not None:
        facts["how_money_left"] = how
    llm = FakeLLM([save_call(**facts), *calls, AssistantMessage(text="ok")])
    result = asyncio.run(Agent(llm, default_registry()).run_turn(case, history, "hi"))
    store.save_turn(case_id, case, result)
    return case_id


def check(store, case_id, *lines) -> tuple[Victim, str | None]:
    victim = Victim(store, case_id, *lines)
    return victim, victim.commands.check_how()


def saved_how(store, case_id) -> str | None:
    return store.load(case_id, TODAY)[0].known.get("how_money_left")


@pytest.mark.parametrize("word", ["yes", "Y", " Yes. ", "haan", "correct!"])
def test_yes_confirms_the_reading_without_a_message_to_the_agent(store, word):
    case_id = with_reading(store)
    victim, message = check(store, case_id, word)
    assert message is None
    assert f'I understood: "{THREAT}"' in victim.text
    assert "How did the money leave your account?" not in victim.text
    case, _ = store.load(case_id, TODAY)
    assert case.confirmed("how_money_left")
    assert check(store, case_id)[0].said == []  # not asked again


def test_no_shows_every_way_and_the_pick_corrects_the_case(store):
    case_id = with_reading(store, LETTER_CALL)
    old = store.outbox(case_id)[0]
    victim, message = check(store, case_id, "no", "2")
    assert f"  2. {TRICKED}" in victim.said
    assert "  5. I'm not sure, or it was something else." in victim.said
    assert message == f"I checked this in the app: {TRICKED} What does that mean for me?"
    assert saved_how(store, case_id) == "credentials_tricked"
    [was, new] = store.outbox(case_id)
    assert (was.id, was.status, new.status) == (
        old.id, OutboxStatus.SUPERSEDED, OutboxStatus.PROPOSED)  # fmt: skip
    assert "Your letter to the bank is updated with this." in victim.said
    assert f"/show {new.id}" in victim.text


def test_not_sure_takes_the_reading_back(store):
    case_id = with_reading(store)
    victim, message = check(store, case_id, "no", "5")
    assert message == "I'm not sure how the money left my account."
    assert saved_how(store, case_id) is None
    assert victim.said[-1] == "Thank you. No letter will say how the money left."


@pytest.mark.parametrize(
    "lines",
    [("will the police come?",), ("no", "will the police come?"), ("no", "6"), ("no", "0"),
     ("no", "²"), ("",), ("no", "")],
)  # fmt: skip
def test_anything_else_leaves_it_open_and_is_not_lost(store, lines):
    case_id = with_reading(store)
    victim, message = check(store, case_id, *lines)
    assert message == (lines[-1] or None)  # goes to the agent as the victim's next message
    assert "I'll ask again later." in victim.text
    case, _ = store.load(case_id, TODAY)
    assert saved_how(store, case_id) == "paid_under_threat" and not case.confirmed("how_money_left")


def test_input_that_ends_leaves_it_open(store):
    case_id = with_reading(store)
    assert check(store, case_id)[1] is None
    assert not store.load(case_id, TODAY)[0].answers


def test_a_correction_says_which_message_is_withdrawn(store):
    case_id = with_reading(store, draft_call())
    draft_id = store.outbox(case_id)[0].id
    victim, message = check(store, case_id, "no", "2")
    assert f"  [withdrawn, because it may say this wrongly: {draft_id}]" in victim.said
    assert "Please write the other message" in message
    assert store.outbox(case_id)[0].status is OutboxStatus.SUPERSEDED


def test_a_letter_approved_without_the_answer_gets_a_warning(store):
    case_id = with_reading(store, LETTER_CALL, how=None)
    draft_id = store.outbox(case_id)[0].id
    victim = Victim(store, case_id, "5", "yes")  # not sure, then approves
    victim.commands(f"/approve {draft_id}")
    assert store.outbox(case_id)[0].status is OutboxStatus.APPROVED
    llm = FakeLLM([save_call(how_money_left="credentials_tricked"), AssistantMessage(text="ok")])
    victim = chat(store, case_id, llm, "I told him the OTP", "yes")
    assert f"the letter you approved earlier ({draft_id}) doesn't have this" in victim.text


# ------------------------------------------------------------------ approving waits for it


def test_nothing_is_approved_while_the_reading_is_open(store):
    case_id = with_reading(store, draft_call())
    draft_id = store.outbox(case_id)[0].id
    victim = Victim(store, case_id, "what is this?", "yes")
    assert victim.commands(f"/approve {draft_id}") == "what is this?"
    assert victim.said[-1] == "Not approved: your answer to that comes first."
    assert body(store, case_id) not in victim.text
    assert store.outbox(case_id)[0].status is OutboxStatus.PROPOSED


def test_a_confirmed_reading_rewrites_the_waiting_letter(store):
    case_id = with_reading(store, draft_call())
    draft_id = store.outbox(case_id)[0].id
    assert "under threat" not in body(store, case_id)  # not confirmed yet: not in it
    victim = Victim(store, case_id, "yes", "yes")
    assert victim.commands(f"/approve {draft_id}") is None
    assert (
        victim.said[-1] == f"Draft {draft_id} no longer fits your answer. Read the new one first."
    )
    old, new = store.outbox(case_id)
    assert (old.status, new.status) == (OutboxStatus.SUPERSEDED, OutboxStatus.PROPOSED)
    assert f"  [new draft {new.id}: reply to your bank." in "\n".join(victim.said)
    assert "Your other waiting letters are updated with this too." in victim.said
    assert "I made this payment myself, under threat from a third party." in new.body
    victim.commands(f"/approve {new.id}")
    assert store.outbox(case_id)[-1].status is OutboxStatus.APPROVED


def test_a_letter_rewritten_by_the_answer_must_be_read_first(store):
    case_id = with_reading(store, LETTER_CALL)
    draft_id = store.outbox(case_id)[0].id
    victim = Victim(store, case_id, "yes", "yes")
    victim.commands(f"/approve {draft_id}")
    new = victim.case.outbox[-1]
    assert victim.said[-1] == (
        f"Draft {draft_id} no longer fits your answer. Read the new one first."
    )
    assert new.status is OutboxStatus.PROPOSED
    victim.commands(f"/approve {new.id}")  # the second "yes"
    assert store.outbox(case_id)[-1].status is OutboxStatus.APPROVED
    assert "under threat" in store.outbox(case_id)[-1].body


def test_the_letter_is_not_approved_before_the_victim_was_asked(store):
    # Nothing was ever saved about it, so the app asks itself, without a suggestion.
    case_id = with_reading(store, LETTER_CALL, how=None)
    draft_id = store.outbox(case_id)[0].id
    assert check(store, case_id)[0].said == []  # not after a reply: there the agent asks
    victim = Victim(store, case_id, "2")
    message = victim.commands(f"/approve {draft_id}")
    assert "I understood" not in victim.text
    assert message.startswith("I checked this in the app: Someone else took the money, with a code")
    assert store.outbox(case_id)[0].status is OutboxStatus.SUPERSEDED


def test_other_messages_need_no_answer_when_nothing_was_read(store):
    case_id = with_reading(store, draft_call(), how=None)
    draft_id = store.outbox(case_id)[0].id
    victim = Victim(store, case_id, "yes")
    victim.commands(f"/approve {draft_id}")
    assert store.outbox(case_id)[0].status is OutboxStatus.APPROVED


# ------------------------------------------------------------------ in the chat


def test_a_correction_reaches_the_agent_as_the_next_message(store):
    case_id = store.create_case()
    llm = FakeLLM(
        [
            save_call(how_money_left="paid_under_threat"),
            AssistantMessage(text="You paid under threat."),
            AssistantMessage(text="Then other rules apply."),
        ]
    )
    victim = chat(store, case_id, llm, "he scared me into telling the OTP", "no", "2")
    message = f"I checked this in the app: {TRICKED} What does that mean for me?"
    assert f"\nYou: {message}" in victim.said
    assert llm.requests[-1].messages[-1].text.startswith(message)
    assert "Agent: Then other rules apply." in victim.text
    assert "(confirmed by the victim)" in llm.requests[-1].system


def test_a_yes_starts_no_turn(store):
    llm = FakeLLM([save_call(how_money_left="paid_under_threat"), AssistantMessage(text="Sorry.")])
    victim = chat(store, store.create_case(), llm, "they threatened me", "yes")
    assert len(llm.requests) == 2 and victim.said[-1].startswith("\n2 model calls")


def test_a_command_can_send_a_message_to_the_agent(store):
    case_id = with_reading(store, LETTER_CALL, how=None)
    draft_id = store.outbox(case_id)[0].id
    llm = FakeLLM([AssistantMessage(text="Your letter says so now.")])
    victim = chat(store, case_id, llm, f"/approve {draft_id}", "2")
    assert "Agent: Your letter says so now." in victim.text


def test_the_chat_shows_what_was_really_saved(store):
    llm = FakeLLM(
        [
            save_call(transaction_date="2027-01-03", gross_loss_inr=40000, credit_card=False,
                      how_money_left="paid_under_threat", reported_to_bank_on="2027-01-04"),
            AssistantMessage(text="Saved."),
            AssistantMessage(text="Your updates have been recorded."),  # seen live: untrue
            save_call(gross_loss_inr=45000, forget=["reported_to_bank_on"]),
            AssistantMessage(text="Changed."),
        ]
    )  # fmt: skip
    victim = chat(store, store.create_case(), llm, "a", "yes", "b", "c")
    shown = [line for line in victim.said if line.startswith(("  [saved", "  [removed"))]
    assert shown == [
        "  [saved in your case: date of the fraud: 3 Jan 2027; amount lost: ₹40,000; by credit "
        "card: no; reported to the bank on: 4 Jan 2027]",
        "  [saved in your case: amount lost: ₹45,000. removed: reported to the bank on]",
    ]


def test_every_fact_has_a_label_or_is_asked_about():
    assert set(FACT_LABELS) | CONFIRM_FIRST == set(CaseFacts.model_fields)
