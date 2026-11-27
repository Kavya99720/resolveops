"""ActionService: take a proposal, let the Gateway decide, store the decision, run what may run.

M5-5a has submit() only. approve() and reject() come in M5-5b.

The model never gets here with an amount or a customer id: the customer id arrives from the
server session, and the amount comes from code (build_proposal). The Gateway decides; this
file only stores and carries out its answer.

Transactions (this class owns them; repository functions never commit):
1. Decision transaction: the row, the approval (if any) and the audit rows are written together
   and committed once. The insert runs inside a SAVEPOINT, so losing a race for the idempotency
   key rolls back only that insert.
2. For EXECUTE, the Executor then runs in its own transaction. The Commerce call is never made
   while the decision transaction is open, and a crash in between leaves a committed EXECUTING
   row that can be replayed with the same key.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable
from datetime import datetime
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
from services.agent.db.models import ActionRequestRecord, AuditActor
from services.agent.gateway.gateway import evaluate
from services.agent.gateway.models import (
    ActionRequest,
    Decision,
    Evidence,
    GatewayDecision,
    PolicyConfig,
    ReasonCode,
)
from services.agent.tools.commerce_client import CommerceAuthError, CommerceUnavailable
from services.agent.tools.formatting import normalize_order_id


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


@dataclasses.dataclass(frozen=True)
class _Context:
    """Who and where an audit row belongs to."""

    session_id: str
    turn_id: str
    customer_id: int
