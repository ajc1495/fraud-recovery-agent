"""The case store: SQLite tables that are the agent's memory between sessions.

The database, not the chat history, is the memory. A victim comes back days or weeks later (the
bank has 45 days to reply, the Ombudsman window runs for months), so each case keeps its facts,
the conversation, an append-only timeline of what happened, and a log of every model call.

Design choices:
- Plain `sqlite3` from the standard library, no ORM, so every query is visible. SQLite in
  development; the same tables move to Postgres for the deployed app.
- One transaction per turn. The facts and the messages of a turn are saved together or not at
  all, so the history can never say "saved" for a fact the database doesn't have.
- Model calls are logged as they happen, outside that transaction: a turn that fails half-way
  has still used tokens, and failures are what we most need to see.
- Messages are stored as JSON in our provider-neutral format, so a case can continue on another
  model. Facts are stored one row per fact, with where they came from: the victim's words, or
  payments read from their SMS and screenshots that they confirmed ('evidence').
- The schema version lives in SQLite's `PRAGMA user_version`, so later versions can migrate.
"""

import json
import sqlite3
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from fraud_recovery.agent import TurnResult
from fraud_recovery.case import Case, FactsUpdate
from fraud_recovery.confirm import FACT, Answer
from fraud_recovery.evidence import Payment, Recorded, Status
from fraud_recovery.llm import Message
from fraud_recovery.llm_log import LLMCall
from fraud_recovery.outbox import OutboxError, OutboxStatus, Proposal, check_transition

_V1 = """
CREATE TABLE cases (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE facts (
    case_id TEXT NOT NULL REFERENCES cases(id),
    name TEXT NOT NULL,
    value_json TEXT NOT NULL,
    source TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (case_id, name)
);
CREATE TABLE messages (
    case_id TEXT NOT NULL REFERENCES cases(id),
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    body_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (case_id, seq)
);
CREATE TABLE events (
    id INTEGER PRIMARY KEY,
    case_id TEXT NOT NULL REFERENCES cases(id),
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    data_json TEXT NOT NULL
);
CREATE INDEX events_by_case ON events (case_id, id);
CREATE TABLE llm_calls (
    id INTEGER PRIMARY KEY,
    case_id TEXT REFERENCES cases(id),
    at TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    latency_ms INTEGER NOT NULL,
    stop_reason TEXT,
    error TEXT
);
CREATE INDEX llm_calls_by_case ON llm_calls (case_id, id);
"""

# Version 2 adds the outbox: drafts the victim approves and sends themselves.
_V2 = """
CREATE TABLE actions (
    case_id TEXT NOT NULL REFERENCES cases(id),
    id TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    to_contact_id TEXT,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    sent_at TEXT,
    PRIMARY KEY (case_id, id)
);
"""

# Version 3 adds what the victim answered in the app itself (confirm.py). `null`: not sure.
_V3 = """
CREATE TABLE answers (
    case_id TEXT NOT NULL REFERENCES cases(id),
    name TEXT NOT NULL,
    value_json TEXT NOT NULL,
    answered_at TEXT NOT NULL,
    PRIMARY KEY (case_id, name)
);
"""

# Version 4 keeps the victim's story with each draft, so code can write the letter again when the
# facts change (drafting.py). Drafts from before have none.
_V4 = """
ALTER TABLE actions ADD COLUMN story TEXT
"""

# Version 5 adds the victim's evidence: SMS and screenshots, masked, and the payments read from
# them, each with what the victim decided (evidence.py, evidence_flow.py). `sha256` is of the masked
# text, or of the screenshot file: a hash of text with an OTP in it could be reversed by trying
# every code.
_V5 = """
CREATE TABLE evidence (
    case_id TEXT NOT NULL REFERENCES cases(id),
    id TEXT NOT NULL,
    kind TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    text TEXT NOT NULL,
    image_path TEXT,
    added_at TEXT NOT NULL,
    PRIMARY KEY (case_id, id)
);
CREATE TABLE payments (
    case_id TEXT NOT NULL REFERENCES cases(id),
    id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    data_json TEXT NOT NULL,
    status TEXT NOT NULL,
    same_as TEXT,
    decided_at TEXT,
    PRIMARY KEY (case_id, id),
    FOREIGN KEY (case_id, evidence_id) REFERENCES evidence(case_id, id)
)
"""

# Each entry upgrades the database by one version. Never edit one that has shipped: add a new one.
MIGRATIONS = (_V1, _V2, _V3, _V4, _V5)
SCHEMA_VERSION = len(MIGRATIONS)

_MESSAGES: TypeAdapter[Message] = TypeAdapter(Message)


class CaseNotFound(KeyError):
    """There is no case with that id."""


@dataclass(frozen=True)
class CaseSummary:
    id: str
    created_at: str
    updated_at: str
    facts: int
    messages: int


@dataclass(frozen=True)
class Evidence:
    """An SMS paste or a screenshot, as kept: masked text, and the blacked-out copy's path."""

    id: str
    kind: str  # "sms" or "screenshot"
    sha256: str
    text: str
    image_path: str | None
    added_at: str


@dataclass(frozen=True)
class Event:
    at: str
    kind: str
    data: dict[str, Any]


def utc_now() -> datetime:
    return datetime.now(UTC)


class CaseStore:
    def __init__(self, path: str | Path, clock: Callable[[], datetime] = utc_now) -> None:
        self.path = str(path)
        self._clock = clock
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # autocommit mode: transactions are opened explicitly in _transaction()
        self._db = sqlite3.connect(self.path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------------ schema

    def _migrate(self) -> None:
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.path} has schema version {version}; this code knows up to {SCHEMA_VERSION}"
            )
        if version == SCHEMA_VERSION:
            return
        # All pending upgrades in one transaction: a failure leaves the old version intact.
        # One statement at a time, because executescript would commit on its own.
        with self._transaction():
            for script in MIGRATIONS[version:]:
                for statement in filter(str.strip, script.split(";")):
                    self._db.execute(statement)
            self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def _now(self) -> str:
        return self._clock().isoformat(timespec="seconds")

    # ------------------------------------------------------------------ cases

    def create_case(self) -> str:
        case_id = uuid.uuid4().hex[:12]
        now = self._now()
        with self._transaction():
            self._db.execute(
                "INSERT INTO cases (id, created_at, updated_at) VALUES (?, ?, ?)",
                (case_id, now, now),
            )
            self._event(case_id, "case_created", {})
        return case_id

    def list_cases(self) -> list[CaseSummary]:
        rows = self._db.execute(
            """
            SELECT c.id, c.created_at, c.updated_at,
                   (SELECT COUNT(*) FROM facts f WHERE f.case_id = c.id) AS facts,
                   (SELECT COUNT(*) FROM messages m WHERE m.case_id = c.id) AS messages
            FROM cases c ORDER BY c.updated_at DESC, c.created_at DESC
            """
        ).fetchall()
        return [CaseSummary(**dict(row)) for row in rows]

    def load(self, case_id: str, today: date) -> tuple[Case, list[Message]]:
        """The case with its saved facts, and the conversation so far."""
        self._require(case_id)
        rows = self._db.execute(
            "SELECT name, value_json FROM facts WHERE case_id = ?", (case_id,)
        ).fetchall()
        known = _facts_from_json({row["name"]: row["value_json"] for row in rows})
        messages = self._db.execute(
            "SELECT body_json FROM messages WHERE case_id = ? ORDER BY seq", (case_id,)
        ).fetchall()
        history = [_MESSAGES.validate_json(row["body_json"]) for row in messages]
        answers = self._db.execute(
            "SELECT name, value_json FROM answers WHERE case_id = ?", (case_id,)
        ).fetchall()
        given = {row["name"]: row["value_json"] for row in answers}
        case = Case(
            today=today,
            known=known,
            outbox=self.outbox(case_id),
            answers=_facts_from_json(given),
            payments=self.payments(case_id),
        )
        return case, history

    def outbox(self, case_id: str) -> list[Proposal]:
        rows = self._db.execute(
            "SELECT id, kind, status, to_contact_id, subject, body, story FROM actions"
            " WHERE case_id = ? ORDER BY created_at, rowid",
            (case_id,),
        ).fetchall()
        return [Proposal(**dict(row)) for row in rows]

    def save_turn(self, case_id: str, case: Case, result: TurnResult) -> None:
        """Save what a turn changed, all at once: facts, new messages and the timeline."""
        self._require(case_id)
        now = self._now()
        with self._transaction():
            saved, forgotten = self._save_facts(case_id, case, now)
            stored = self._db.execute(
                "SELECT COUNT(*) FROM messages WHERE case_id = ?", (case_id,)
            ).fetchone()[0]
            if len(result.messages) < stored:
                raise ValueError("the turn's messages are shorter than the stored conversation")
            for seq, message in enumerate(result.messages[stored:], start=stored):
                self._db.execute(
                    "INSERT INTO messages (case_id, seq, role, body_json, created_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (case_id, seq, message.role, message.model_dump_json(), now),
                )

            added, superseded = self._save_outbox(case_id, case.outbox, now)

            if saved:
                self._event(case_id, "facts_saved", {"names": saved})
            if forgotten:
                self._event(case_id, "facts_forgotten", {"names": forgotten})
            self._outbox_events(case_id, added, superseded)
            self._event(
                case_id,
                "turn",
                {
                    "stopped": result.stopped,
                    "error": result.error,
                    "masked": list(result.masked),
                    "blocked": list(result.blocked),
                    "ungrounded": list(result.ungrounded),
                    "model_calls": result.model_calls,
                    "tools": [r.name for r in result.tool_calls],
                    "tool_errors": [r.name for r in result.tool_calls if r.is_error],
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                },
            )
            self._db.execute("UPDATE cases SET updated_at = ? WHERE id = ?", (now, case_id))

    def save_answer(self, case_id: str, case: Case, answer: Answer) -> None:
        """Save the victim's answer to the app's question, with the drafts it changed.

        The timeline keeps what the model had suggested next to what the victim said: on real
        cases that measures how often the model gets this fact wrong.
        """
        self._require(case_id)
        now = self._now()
        with self._transaction():
            self._save_facts(case_id, case, now)
            self._db.execute(
                """
                INSERT INTO answers (case_id, name, value_json, answered_at) VALUES (?, ?, ?, ?)
                ON CONFLICT (case_id, name) DO UPDATE
                SET value_json = excluded.value_json, answered_at = excluded.answered_at
                """,
                (case_id, FACT, json.dumps(answer.answer), now),
            )
            added, superseded = self._save_outbox(case_id, case.outbox, now)
            self._event(
                case_id,
                "fact_answered",
                {"name": FACT, "suggested": answer.suggested, "answer": answer.answer},
            )
            self._outbox_events(case_id, added, superseded)
            self._db.execute("UPDATE cases SET updated_at = ? WHERE id = ?", (now, case_id))

    def _save_facts(
        self, case_id: str, case: Case, now: str, source: str = "victim"
    ) -> tuple[list[str], list[str]]:
        """Bring the stored facts in line with the case: the names saved and forgotten."""
        old = {
            row["name"]: row["value_json"]
            for row in self._db.execute(
                "SELECT name, value_json FROM facts WHERE case_id = ?", (case_id,)
            )
        }
        new = _facts_as_json(case.known)
        saved = sorted(name for name, value in new.items() if old.get(name) != value)
        forgotten = sorted(old.keys() - new.keys())
        for name in saved:
            self._db.execute(
                """
                INSERT INTO facts (case_id, name, value_json, source, recorded_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (case_id, name) DO UPDATE
                SET value_json = excluded.value_json, source = excluded.source,
                    recorded_at = excluded.recorded_at
                """,
                (case_id, name, new[name], source, now),
            )
        for name in forgotten:
            self._db.execute("DELETE FROM facts WHERE case_id = ? AND name = ?", (case_id, name))
        if FACT not in case.answers:  # the fact was taken back, so the answer is too
            self._db.execute("DELETE FROM answers WHERE case_id = ? AND name = ?", (case_id, FACT))
        return saved, forgotten

    def _outbox_events(self, case_id: str, added: list[Proposal], superseded: list[str]) -> None:
        for proposal in added:
            self._event(case_id, "action_proposed", {"id": proposal.id, "kind": proposal.kind})
        if superseded:
            self._event(case_id, "action_superseded", {"ids": superseded})

    def _save_outbox(
        self, case_id: str, outbox: list[Proposal], now: str
    ) -> tuple[list[Proposal], list[str]]:
        """A turn can only add drafts and supersede pending ones. Never approve: see decide()."""
        stored = {
            row["id"]: OutboxStatus(row["status"])
            for row in self._db.execute(
                "SELECT id, status FROM actions WHERE case_id = ?", (case_id,)
            )
        }
        added: list[Proposal] = []
        superseded: list[str] = []
        for proposal in outbox:
            if proposal.id not in stored:
                if proposal.status not in (OutboxStatus.PROPOSED, OutboxStatus.SUPERSEDED):
                    raise OutboxError(f"a turn can't save draft {proposal.id} as {proposal.status}")
                self._db.execute(
                    """
                    INSERT INTO actions (case_id, id, kind, status, to_contact_id, subject, body,
                                         story, content_sha256, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        case_id,
                        proposal.id,
                        proposal.kind,
                        proposal.status,
                        proposal.to_contact_id,
                        proposal.subject,
                        proposal.body,
                        proposal.story,
                        proposal.content_hash,
                        now,
                    ),
                )
                added.append(proposal)
                if proposal.status is OutboxStatus.SUPERSEDED:
                    superseded.append(proposal.id)
            elif (
                proposal.status is OutboxStatus.SUPERSEDED
                and stored[proposal.id] is OutboxStatus.PROPOSED
            ):
                self._db.execute(
                    "UPDATE actions SET status = 'superseded', decided_at = ?"
                    " WHERE case_id = ? AND id = ? AND status = 'proposed'",
                    (now, case_id, proposal.id),
                )
                superseded.append(proposal.id)
            # Any other difference means memory is out of date (say, the victim approved the
            # draft since): the database wins.
        return added, superseded

    def decide(
        self,
        case_id: str,
        action_id: str,
        new: OutboxStatus,
        approved_hash: str | None = None,
    ) -> Proposal:
        """The victim's decision on a draft, outside any turn: approve, reject, or "I sent it".

        Approving needs the hash of the exact text the victim was shown, so an approval can
        never apply to a different text.
        """
        self._require(case_id)
        now = self._now()
        with self._transaction():
            row = self._db.execute(
                "SELECT id, kind, status, to_contact_id, subject, body, story, content_sha256"
                " FROM actions WHERE case_id = ? AND id = ?",
                (case_id, action_id),
            ).fetchone()
            if row is None:
                raise OutboxError(f"there is no draft {action_id!r} in this case")
            fields = dict(row)
            stored_hash = fields.pop("content_sha256")
            proposal = Proposal(**fields)
            if proposal.content_hash != stored_hash:
                raise OutboxError(f"draft {action_id} was changed after it was saved")
            check_transition(proposal.status, new)
            if new is OutboxStatus.APPROVED and approved_hash != proposal.content_hash:
                raise OutboxError("that isn't the text that is stored; show the draft again")
            column = "sent_at" if new is OutboxStatus.SENT else "decided_at"
            self._db.execute(
                f"UPDATE actions SET status = ?, {column} = ?"  # noqa: S608 (column is fixed)
                " WHERE case_id = ? AND id = ? AND status = ?",
                (new, now, case_id, action_id, proposal.status),
            )
            self._event(
                case_id,
                f"action_{new}",
                {"id": action_id, "kind": proposal.kind, "sha256": proposal.content_hash},
            )
            self._db.execute("UPDATE cases SET updated_at = ? WHERE id = ?", (now, case_id))
        return proposal.model_copy(update={"status": new})

    # ------------------------------------------------------------------ evidence

    def add_evidence(
        self,
        case_id: str,
        kind: str,
        sha256: str,
        text: str,
        payments: list[Payment],
        image_path: str | None = None,
        statuses: list[Status] | None = None,
    ) -> tuple[Evidence, list[Recorded]]:
        """Keep an SMS paste or a screenshot and the payments read from it, all at once. Each
        payment starts as `statuses` says (by default: found, so the victim decides)."""
        self._require(case_id)
        if kind not in ("sms", "screenshot"):
            raise ValueError(f"unknown kind of evidence: {kind}")
        if statuses is None:
            statuses = [Status.FOUND] * len(payments)
        if len(statuses) != len(payments):
            raise ValueError("one status for each payment")
        now = self._now()
        with self._transaction():
            evidence = Evidence(
                f"e{self._count(case_id, 'evidence') + 1}", kind, sha256, text, image_path, now
            )
            self._db.execute(
                "INSERT INTO evidence (case_id, id, kind, sha256, text, image_path, added_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (case_id, evidence.id, kind, sha256, text, image_path, now),
            )
            first = self._count(case_id, "payments") + 1
            recorded = [
                Recorded(f"p{n}", evidence.id, payment, status)
                for n, (payment, status) in enumerate(zip(payments, statuses, strict=True), first)
            ]
            for record in recorded:
                self._db.execute(
                    "INSERT INTO payments (case_id, id, evidence_id, data_json, status)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (
                        case_id,
                        record.id,
                        evidence.id,
                        record.payment.model_dump_json(),
                        record.status,
                    ),
                )
            self._event(
                case_id,
                "evidence_added",
                {"id": evidence.id, "kind": kind, "payments": [r.id for r in recorded]},
            )
            self._db.execute("UPDATE cases SET updated_at = ? WHERE id = ?", (now, case_id))
        return evidence, recorded

    def evidence(self, case_id: str) -> list[Evidence]:
        rows = self._db.execute(
            "SELECT id, kind, sha256, text, image_path, added_at FROM evidence"
            " WHERE case_id = ? ORDER BY rowid",
            (case_id,),
        ).fetchall()
        return [Evidence(**dict(row)) for row in rows]

    def payments(self, case_id: str) -> list[Recorded]:
        rows = self._db.execute(
            "SELECT id, evidence_id, data_json, status, same_as FROM payments"
            " WHERE case_id = ? ORDER BY rowid",
            (case_id,),
        ).fetchall()
        return [
            Recorded(
                row["id"],
                row["evidence_id"],
                Payment.model_validate_json(row["data_json"]),
                Status(row["status"]),
                row["same_as"],
            )
            for row in rows
        ]

    def decide_payment(
        self, case_id: str, payment_id: str, status: Status, same_as: str | None = None
    ) -> Recorded:
        """What the victim said about one payment. Its data never changes: only its status."""
        self._require(case_id)
        if (status is Status.SAME) != (same_as is not None):
            raise ValueError("a payment is the same as another exactly when it names which one")
        now = self._now()
        with self._transaction():
            changed = self._db.execute(
                "UPDATE payments SET status = ?, same_as = ?, decided_at = ?"
                " WHERE case_id = ? AND id = ?",
                (status, same_as, now, case_id, payment_id),
            ).rowcount
            if changed != 1:
                raise KeyError(f"there is no payment {payment_id!r} in this case")
            self._event(
                case_id, "payment_decided", {"id": payment_id, "status": status, "same_as": same_as}
            )
            self._db.execute("UPDATE cases SET updated_at = ? WHERE id = ?", (now, case_id))
        return next(r for r in self.payments(case_id) if r.id == payment_id)

    def save_evidence_facts(self, case_id: str, case: Case) -> list[str]:
        """Save facts the victim took from the payments they confirmed: the names saved."""
        self._require(case_id)
        now = self._now()
        with self._transaction():
            saved, forgotten = self._save_facts(case_id, case, now, source="evidence")
            if saved:
                self._event(case_id, "facts_saved", {"names": saved, "source": "evidence"})
            if forgotten:
                self._event(case_id, "facts_forgotten", {"names": forgotten, "source": "evidence"})
            self._db.execute("UPDATE cases SET updated_at = ? WHERE id = ?", (now, case_id))
        return saved

    # ------------------------------------------------------------------ timeline and costs

    def events(self, case_id: str) -> list[Event]:
        rows = self._db.execute(
            "SELECT at, kind, data_json FROM events WHERE case_id = ? ORDER BY id", (case_id,)
        ).fetchall()
        return [Event(row["at"], row["kind"], json.loads(row["data_json"])) for row in rows]

    def log_llm_call(self, case_id: str | None, call: LLMCall) -> None:
        self._db.execute(
            """
            INSERT INTO llm_calls (case_id, at, model, input_tokens, output_tokens, cost_usd,
                                   latency_ms, stop_reason, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case_id,
                self._now(),
                call.model,
                call.input_tokens,
                call.output_tokens,
                call.cost_usd,
                call.latency_ms,
                call.stop_reason,
                call.error,
            ),
        )

    def llm_calls(self, case_id: str) -> list[LLMCall]:
        rows = self._db.execute(
            """
            SELECT model, input_tokens, output_tokens, cost_usd, latency_ms, stop_reason, error
            FROM llm_calls WHERE case_id = ? ORDER BY id
            """,
            (case_id,),
        ).fetchall()
        return [LLMCall(**dict(row)) for row in rows]

    # ------------------------------------------------------------------ helpers

    def _count(self, case_id: str, table: str) -> int:
        """The rows a case has in a table (`table` is one of ours, never from input)."""
        query = f"SELECT COUNT(*) FROM {table} WHERE case_id = ?"  # noqa: S608
        return self._db.execute(query, (case_id,)).fetchone()[0]

    def _require(self, case_id: str) -> None:
        row = self._db.execute("SELECT 1 FROM cases WHERE id = ?", (case_id,)).fetchone()
        if row is None:
            raise CaseNotFound(f"no case with id {case_id!r}")

    def _event(self, case_id: str, kind: str, data: dict[str, Any]) -> None:
        self._db.execute(
            "INSERT INTO events (case_id, at, kind, data_json) VALUES (?, ?, ?, ?)",
            (case_id, self._now(), kind, json.dumps(data, ensure_ascii=False)),
        )


def _facts_as_json(known: dict[str, Any]) -> dict[str, str]:
    """Each fact as JSON text, through FactsUpdate so dates and amounts serialise the same way."""
    if not known:
        return {}
    plain = FactsUpdate.model_validate(known).model_dump(
        mode="json", exclude_unset=True, exclude={"forget"}
    )
    return {name: json.dumps(value, ensure_ascii=False) for name, value in plain.items()}


def _facts_from_json(stored: dict[str, str]) -> dict[str, Any]:
    """Back through FactsUpdate, so dates, amounts and outcomes get their real types again."""
    plain = {name: json.loads(value) for name, value in stored.items()}
    return FactsUpdate.model_validate(plain).model_dump(exclude_unset=True, exclude={"forget"})
