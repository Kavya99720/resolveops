"""ActionService: take a proposal, let the Gateway decide, store the decision, run what may run.

submit() (M5-5a) decides a proposal. approve() and reject() (M5-5b) let a human decide an
approval that submit() opened. They are called by the ops side only; the model never calls them.

The model never gets here with an amount or a customer id: the customer id arrives from the
server session, and the amount comes from code (build_proposal). The Gateway decides; this
file only stores and carries out its answer.

A human approval can waive REVIEW reasons only. On approve() the proposal is rebuilt from FRESH
evidence and the Gateway runs again (with `now` = the time the customer asked, so a slow reviewer
cannot make a valid claim expire). A hard DENY, a changed amount or changed items block the
approval. A person can never override a hard-deny rule.

Transactions (this class owns them; repository functions never commit):
1. Decision transaction: the row, the approval (if any) and the audit rows are written together
   and committed once. The insert runs inside a SAVEPOINT, so losing a race for the idempotency
   key rolls back only that insert.
2. For EXECUTE (or an approved request), the Executor then runs in its own transaction. The
   Commerce write is never made while the decision transaction is open, and a crash in between
   leaves a committed EXECUTING row that can be replayed with the same key.
3. approve() reads Commerce (reads only) while the approval row is locked; every exit commits,
   which releases the lock.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from services.agent.actions.evidence import EvidenceBuilder
from services.agent.actions.executor import Executor
from services.agent.actions.outcome import (
    ActionOutcome,
    outcome_for_record,
    unavailable_outcome,
)
from services.agent.actions.proposals import Proposal, ProposalInput, build_proposal
from services.agent.db import repository
from services.agent.db.models import (
    ActionRequestRecord,
    ActionStatus,
    ApprovalRecord,
    ApprovalStatus,
    AuditActor,
)
from services.agent.gateway.gateway import evaluate
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Decision,
    Evidence,
    GatewayDecision,
    PolicyConfig,
    ReasonCode,
    is_waivable,
)
from services.agent.tools.commerce_client import CommerceAuthError, CommerceUnavailable
from services.agent.tools.formatting import normalize_order_id

MAX_DECIDED_BY = 60  # matches approvals.decided_by (String(60))
MAX_NOTE = 500
BLOCKED_PREFIX = "BLOCKED_BY_GATEWAY"
# Block codes that are not Gateway reason codes (the fresh proposal differs from the stored one).
BLOCK_AMOUNT_CHANGED = "APPROVAL_AMOUNT_CHANGED"
BLOCK_ITEMS_CHANGED = "APPROVAL_ITEMS_CHANGED"


def policy_config_hash(config: PolicyConfig) -> str:
    """A stable fingerprint of the limits in force (sha256 of the config as sorted JSON)."""
    raw = json.dumps(dataclasses.asdict(config), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def evidence_snapshot(evidence: Evidence) -> dict[str, Any]:
    """The Evidence as plain JSON. It holds ids, amounts, statuses and times; no names or contacts."""
    snapshot = _jsonable(evidence)
    assert isinstance(snapshot, dict)
    return snapshot


def _jsonable(value: Any) -> Any:
    """Turn dataclasses, tuples, sets, enums and datetimes into JSON-safe values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


class ActionService:
    """Decides, stores and carries out action requests."""

    def __init__(
        self,
        evidence: EvidenceBuilder,
        executor: Executor,
        config: PolicyConfig,
        clock: Callable[[], datetime],
    ) -> None:
        """Create the service. `clock` returns the current time and must be timezone-aware."""
        self._evidence = evidence
        self._executor = executor
        self._config = config
        self._clock = clock
        self._policy_hash = policy_config_hash(config)

    def submit(
        self,
        db: Session,
        session_id: str,
        turn_id: str,
        customer_id: int,
        proposal: ProposalInput,
    ) -> ActionOutcome:
        """Decide one proposal for the session customer and return what the customer may be told.

        customer_id comes from the server session. A repeat of an active request returns the
        ORIGINAL outcome and executes nothing. If Commerce cannot be reached, nothing is
        decided: only an audit row is stored and a safe "try again" outcome is returned.
        """
        ctx = _Context(session_id, turn_id, customer_id)
        order_id = normalize_order_id(proposal.order_id)
        self._audit(
            db,
            AuditActor.AGENT,
            "PROPOSAL_RECEIVED",
            "proposal",
            ctx,
            {
                "action_type": proposal.action_type.value,
                "order_id": order_id,
                "reason": None if proposal.reason is None else proposal.reason.value,
                "refund_id": proposal.refund_id,
            },
        )
        try:
            evidence = self._evidence.build(db, customer_id, proposal.order_id or "")
        except (CommerceUnavailable, CommerceAuthError) as exc:
            self._audit(
                db,
                AuditActor.SYSTEM,
                "EVIDENCE_UNAVAILABLE",
                "proposal",
                ctx,
                {"error": type(exc).__name__, "action_type": proposal.action_type.value},
            )
            db.commit()
            return unavailable_outcome()

        built = build_proposal(proposal, evidence)
        if built.request is None:
            return self._store_refusal(db, ctx, proposal, built, evidence, order_id)
        return self._decide_and_store(db, ctx, built, built.request, evidence)

    # ---------- human decisions (M5-5b) ----------

    def approve(
        self, db: Session, approval_id: int, decided_by: str, note: str | None = None
    ) -> ActionOutcome:
        """A human approves. The request is re-checked on fresh evidence, then executed.

        decided_by comes from server auth (the ops label), never from the model: blank or over
        60 characters raises ValueError, and a note over 500 characters raises ValueError.
        Raises LookupError for an unknown approval. An approval that is not PENDING is a no-op
        that returns the stored outcome. A hard DENY, a changed amount or changed items block
        the approval (both rows REJECTED). A Commerce outage changes nothing.
        """
        who, clean_note = _validate_decision(decided_by, note)
        approval, record, ctx = self._open_decision(db, approval_id)
        early = self._ignore_if_not_open(db, approval, record, ctx, who)
        if early is not None:
            return early
        waived: list[str] = list(record.reason_codes or [])
        if record.action_type != ActionType.ESCALATE_TO_HUMAN:  # escalation: acknowledge only
            try:
                blocked, waived = self._recheck(db, record)
            except (CommerceUnavailable, CommerceAuthError) as exc:
                self._audit(
                    db,
                    AuditActor.SYSTEM,
                    "EVIDENCE_UNAVAILABLE",
                    f"action_request:{record.id}",
                    ctx,
                    {"error": type(exc).__name__, "approval_id": approval.id},
                    record.id,
                )
                db.commit()  # approval stays PENDING; this also releases the row lock
                return unavailable_outcome()
            if blocked:
                return self._block(db, approval, record, ctx, blocked, who, clean_note)

        now = self._clock()
        repository.decide_approval(
            db, approval, status=ApprovalStatus.APPROVED, decided_by=who, note=clean_note, now=now
        )
        repository.set_status(db, record, ActionStatus.APPROVED, now)
        repository.set_status(db, record, ActionStatus.EXECUTING, now)
        self._audit(
            db,
            AuditActor.OPS,
            "APPROVAL_APPROVED",
            f"action_request:{record.id}",
            ctx,
            {
                "approval_id": approval.id,
                "decided_by": who,
                "waived_reason_codes": waived,
                "amount_paise": record.amount_paise,
            },
            record.id,
        )
        db.commit()  # the decision is stored BEFORE any Commerce write
        return self._executor.execute(db, record.id)

    def reject(
        self, db: Session, approval_id: int, decided_by: str, note: str | None = None
    ) -> ActionOutcome:
        """A human refuses. No Commerce call and no evidence is read.

        Same validation and same no-op rules as approve().
        """
        who, clean_note = _validate_decision(decided_by, note)
        approval, record, ctx = self._open_decision(db, approval_id)
        early = self._ignore_if_not_open(db, approval, record, ctx, who)
        if early is not None:
            return early
        now = self._clock()
        repository.decide_approval(
            db, approval, status=ApprovalStatus.REJECTED, decided_by=who, note=clean_note, now=now
        )
        repository.set_status(db, record, ActionStatus.REJECTED, now)
        self._audit(
            db,
            AuditActor.OPS,
            "APPROVAL_REJECTED",
            f"action_request:{record.id}",
            ctx,
            {"approval_id": approval.id, "decided_by": who},
            record.id,
        )
        db.commit()
        return outcome_for_record(record)

    def _open_decision(
        self, db: Session, approval_id: int
    ) -> tuple[ApprovalRecord, ActionRequestRecord, _Context]:
        """Lock the approval row and load its action. Raises LookupError if either is missing."""
        approval = repository.get_approval_for_update(db, approval_id)
        if approval is None:
            raise LookupError("unknown approval")
        record = repository.get_action_request(db, approval.action_request_id)
        if record is None:
            raise LookupError("unknown action request")
        return approval, record, _Context(record.session_id, record.turn_id, record.customer_id)

    def _ignore_if_not_open(
        self,
        db: Session,
        approval: ApprovalRecord,
        record: ActionRequestRecord,
        ctx: _Context,
        who: str,
    ) -> ActionOutcome | None:
        """No-op answers: a decided approval, or an action that is not waiting. None = go on."""
        if approval.status != ApprovalStatus.PENDING:
            actor, event = AuditActor.OPS, "APPROVAL_REPEAT_IGNORED"
        elif record.status != ActionStatus.PENDING_APPROVAL:
            actor, event = AuditActor.SYSTEM, "APPROVAL_STATE_MISMATCH"
        else:
            return None
        self._audit(
            db,
            actor,
            event,
            f"action_request:{record.id}",
            ctx,
            {
                "approval_id": approval.id,
                "decided_by": who,
                "approval_status": str(approval.status),
                "action_status": str(record.status),
            },
            record.id,
        )
        db.commit()
        return outcome_for_record(record)

    def _recheck(
        self, db: Session, record: ActionRequestRecord
    ) -> tuple[list[str], list[str]]:
        """Rebuild the proposal from FRESH evidence and run the Gateway again.

        Returns (blocking codes, waived review codes). Blocking codes are empty when the human
        may go ahead. The Gateway's `now` is the time the customer asked (created_at), so the
        reviewer's delay cannot expire a valid claim; everything else in the evidence is fresh.
        Lets CommerceUnavailable / CommerceAuthError through; the caller handles them.
        """
        proposal = ProposalInput(
            action_type=record.action_type,
            order_id=record.order_id,
            reason=record.reason,
            refund_id=int(record.refund_id) if record.refund_id else None,
        )
        evidence = self._evidence.build(
            db, record.customer_id, record.order_id or "", exclude_action_id=record.id
        )
        built = build_proposal(proposal, evidence)
        request = built.request
        if request is None:
            return [code.value for code in built.refusal_codes], []
        blocked: list[str] = []
        if request.amount_paise != record.amount_paise:
            blocked.append(BLOCK_AMOUNT_CHANGED)
        if record.action_type == ActionType.REQUEST_RESHIPMENT and built.items != _stored_items(
            record
        ):
            blocked.append(BLOCK_ITEMS_CHANGED)
        decision = evaluate(request, evidence, self._config, _aware(record.created_at))
        reasons = decision.reason_codes
        if decision.decision == Decision.DENY or not is_waivable(reasons):
            blocked.extend(code.value for code in reasons)
        return blocked, [code.value for code in reasons]

    def _block(
        self,
        db: Session,
        approval: ApprovalRecord,
        record: ActionRequestRecord,
        ctx: _Context,
        codes: list[str],
        who: str,
        note: str | None,
    ) -> ActionOutcome:
        """The Gateway (or a changed fact) stops the approval: both rows REJECTED. No Commerce call."""
        now = self._clock()
        text = f"{BLOCKED_PREFIX} {', '.join(codes)}"
        if note:
            text = f"{text} | {note}"
        repository.decide_approval(
            db, approval, status=ApprovalStatus.REJECTED, decided_by=who, note=text, now=now
        )
        repository.set_status(db, record, ActionStatus.REJECTED, now)
        self._audit(
            db,
            AuditActor.GATEWAY,
            "APPROVAL_BLOCKED",
            f"action_request:{record.id}",
            ctx,
            {"approval_id": approval.id, "decided_by": who, "reason_codes": codes},
            record.id,
        )
        db.commit()
        known = {code.value for code in ReasonCode}
        shown = tuple(ReasonCode(code) for code in codes if code in known)
        return dataclasses.replace(outcome_for_record(record), reason_codes=shown)

    # ---------- stored decisions ----------

    def _store_refusal(
        self,
        db: Session,
        ctx: _Context,
        proposal: ProposalInput,
        built: Proposal,
        evidence: Evidence,
        order_id: str | None,
    ) -> ActionOutcome:
        """Code refused the proposal before the Gateway: keep a DENIED row and audit it."""
        now = self._clock()
        self._audit(
            db,
            AuditActor.GATEWAY,
            "PROPOSAL_REFUSED",
            "proposal",
            ctx,
            {"reason_codes": [c.value for c in built.refusal_codes]},
        )
        record = repository.create_refused_request(
            db,
            customer_id=ctx.customer_id,
            action_type=proposal.action_type,
            order_id=order_id,
            reason=None if proposal.reason is None else proposal.reason.value,
            refund_id=proposal.refund_id,
            reason_codes=built.refusal_codes,
            now=now,
            turn_id=ctx.turn_id,
            session_id=ctx.session_id,
            policy_config_hash=self._policy_hash,
            evidence=evidence_snapshot(evidence),
            details={"amount_basis": built.amount_basis},
        )
        self._audit(
            db,
            AuditActor.GATEWAY,
            "ACTION_DENIED",
            f"action_request:{record.id}",
            ctx,
            {"reason_codes": [c.value for c in built.refusal_codes]},
            record.id,
        )
        db.commit()
        return outcome_for_record(record)

    def _decide_and_store(
        self,
        db: Session,
        ctx: _Context,
        built: Proposal,
        request: ActionRequest,
        evidence: Evidence,
    ) -> ActionOutcome:
        """Run the Gateway and store its answer (see the module docstring for the transaction)."""
        now = self._clock()
        decision = evaluate(request, evidence, self._config, now)
        if ReasonCode.DUPLICATE_ACTION in decision.reason_codes:
            original = repository.find_active_by_key(db, decision.idempotency_key)
            if original is not None:
                return self._return_original(db, ctx, original)
            # The holder finished or failed since the evidence was read: fall through, store a DENY.
        try:
            with db.begin_nested():  # SAVEPOINT: a lost race rolls back only this insert
                record = self._store_decision(db, ctx, built, request, evidence, decision, now)
        except IntegrityError:
            original = repository.find_active_by_key(db, decision.idempotency_key)
            if original is None:
                raise
            return self._return_original(db, ctx, original)
        db.commit()
        if decision.decision == Decision.EXECUTE:
            return self._executor.execute(db, record.id)
        return outcome_for_record(record)

    def _store_decision(
        self,
        db: Session,
        ctx: _Context,
        built: Proposal,
        request: ActionRequest,
        evidence: Evidence,
        decision: GatewayDecision,
        now: datetime,
    ) -> ActionRequestRecord:
        """Insert the row, the approval (if needed) and the audit rows. Does not commit."""
        details: dict[str, Any] = {"amount_basis": built.amount_basis}
        if built.items:
            details["items"] = [[sku, qty] for sku, qty in built.items]
        record = repository.create_action_request(
            db,
            customer_id=ctx.customer_id,
            request=request,
            decision=decision,
            now=now,
            turn_id=ctx.turn_id,
            session_id=ctx.session_id,
            policy_config_hash=self._policy_hash,
            evidence=evidence_snapshot(evidence),
            details=details,
        )
        entity = f"action_request:{record.id}"
        codes = [c.value for c in decision.reason_codes]
        self._audit(
            db,
            AuditActor.GATEWAY,
            "GATEWAY_DECIDED",
            entity,
            ctx,
            {
                "decision": decision.decision.value,
                "reason_codes": codes,
                "amount_paise": request.amount_paise,
                "amount_basis": built.amount_basis,
                "policy_config_hash": self._policy_hash,
            },
            record.id,
        )
        if decision.decision == Decision.DENY:
            self._audit(
                db, AuditActor.GATEWAY, "ACTION_DENIED", entity, ctx, {"reason_codes": codes}, record.id
            )
        elif decision.decision == Decision.NEEDS_APPROVAL:
            repository.create_approval(db, record, now, built.case_summary)
            self._audit(
                db,
                AuditActor.GATEWAY,
                "APPROVAL_REQUESTED",
                entity,
                ctx,
                {"reason_codes": codes},
                record.id,
            )
        else:
            self._audit(
                db,
                AuditActor.GATEWAY,
                "EXECUTION_QUEUED",
                entity,
                ctx,
                {"amount_paise": request.amount_paise},
                record.id,
            )
        return record

    def _return_original(
        self, db: Session, ctx: _Context, original: ActionRequestRecord
    ) -> ActionOutcome:
        """A repeat: audit it, change nothing else, and give back the original outcome."""
        self._audit(
            db,
            AuditActor.SYSTEM,
            "DUPLICATE_RETURNED",
            f"action_request:{original.id}",
            ctx,
            {"original_status": str(original.status)},
            original.id,
        )
        db.commit()
        return outcome_for_record(original)

    def _audit(
        self,
        db: Session,
        actor: AuditActor,
        event: str,
        entity: str,
        ctx: _Context,
        payload: dict[str, Any],
        action_request_id: int | None = None,
    ) -> None:
        """Add one audit row with the session, turn and customer links. Does not commit."""
        repository.append_audit(
            db,
            actor=actor,
            event=event,
            entity=entity,
            payload=payload,
            now=self._clock(),
            action_request_id=action_request_id,
            session_id=ctx.session_id,
            turn_id=ctx.turn_id,
            customer_id=ctx.customer_id,
        )


def _validate_decision(decided_by: str, note: str | None) -> tuple[str, str | None]:
    """Check the ops label and note. Returns (decided_by stripped, note or None).

    Raises ValueError (without echoing the text) for a blank or over-long label, or a long note.
    """
    who = decided_by.strip() if isinstance(decided_by, str) else ""
    if not who or len(who) > MAX_DECIDED_BY:
        raise ValueError(f"decided_by must be 1 to {MAX_DECIDED_BY} characters")
    if note is not None and len(note) > MAX_NOTE:
        raise ValueError(f"note must be at most {MAX_NOTE} characters")
    return who, ((note or "").strip() or None)


def _aware(value: datetime) -> datetime:
    """A stored time as timezone-aware (SQLite gives back naive times; ours are UTC)."""
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _stored_items(record: ActionRequestRecord) -> tuple[tuple[str, int], ...]:
    """The reshipment items saved with the request, as (sku, qty) pairs."""
    raw = (record.details or {}).get("items") or []
    return tuple((str(sku), int(qty)) for sku, qty in raw)


@dataclasses.dataclass(frozen=True)
class _Context:
    """Who and where an audit row belongs to (session and turn may be missing on old rows)."""

    session_id: str | None
    turn_id: str | None
    customer_id: int
