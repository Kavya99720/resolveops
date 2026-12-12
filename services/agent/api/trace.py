"""The decision trail of one turn, for the behind-the-scenes panel.

Built by code from the turn's own records. Rules: codes, names, numbers and statuses only. It never
carries tool output, model text, policy text, ToolCallRecord.internal_reason (the one field that
tells "not_owned" from "missing") or a request id. The amount comes from the Gateway's stored
decision, never from the model, and the auto limit from the same PolicyConfig the Gateway uses.
"""

from __future__ import annotations

from collections.abc import Iterable

from services.agent.actions.outcome import ActionOutcome
from services.agent.actions.proposals import ProposalInput
from services.agent.api.schemas import (
    TraceGatewayOut,
    TraceLookupOut,
    TraceOut,
    TraceProposalOut,
)
from services.agent.tools.formatting import normalize_order_id
from services.agent.tools.results import ToolResult, TurnSummary

PROPOSE_TOOL = "propose_action"  # shown as the proposal block, not as a lookup


def build_trace(
    summary: TurnSummary,
    tool_results: Iterable[ToolResult],
    proposal: ProposalInput | None,
    outcome: ActionOutcome | None,
    auto_limit_paise: int | None,
) -> TraceOut:
    """The trace of one turn. `auto_limit_paise` is read from the Gateway's PolicyConfig by the caller."""
    lookups = [
        TraceLookupOut(tool=r.record.tool_name, status=str(r.record.status))
        for r in tool_results
        if r.record.tool_name != PROPOSE_TOOL
    ]
    return TraceOut(
        ended_reason=summary.ended_reason,
        llm_calls=summary.llm_calls,
        tool_steps=summary.tool_steps,
        latency_ms=summary.latency_ms,
        promise_replaced=summary.promise_replaced,
        lookups=lookups,
        proposal=_proposal_block(proposal, outcome),
        gateway=_gateway_block(outcome, auto_limit_paise),
        audit_written=outcome is not None and outcome.action_request_id is not None,
    )


def _proposal_block(proposal: ProposalInput | None, outcome: ActionOutcome | None) -> TraceProposalOut | None:
    if proposal is None:
        return None
    return TraceProposalOut(
        action_type=str(proposal.action_type),
        reason=None if proposal.reason is None else str(proposal.reason),
        order_id=normalize_order_id(proposal.order_id),  # a clean id or None, never raw model text
        amount_paise=None if outcome is None else outcome.amount_paise,
    )


def _gateway_block(outcome: ActionOutcome | None, auto_limit_paise: int | None) -> TraceGatewayOut | None:
    if outcome is None:
        return None
    return TraceGatewayOut(
        decision=None if outcome.decision is None else str(outcome.decision),
        reason_codes=[str(code) for code in outcome.reason_codes],
        outcome_kind=str(outcome.kind),
        action_status=None if outcome.status is None else str(outcome.status),
        auto_limit_paise=auto_limit_paise,
    )
