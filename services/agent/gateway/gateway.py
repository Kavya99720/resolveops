"""The Action Gateway: decides EXECUTE, NEEDS_APPROVAL or DENY.

Pure code. No database, HTTP, LLM or global clock: everything arrives as plain
data, and the current time is passed in as `now`.
"""

from __future__ import annotations

from datetime import datetime

from .models import (
    ActionRequest,
    ActionType,
    Decision,
    Evidence,
    GatewayDecision,
    PolicyConfig,
    ReasonCode,
)
from .rules import (
    Reasons,
    Rule,
    check_action_limit,
    check_cod_unpaid,
    check_customer_limit,
    check_duplicate_charge,
    check_escalation,
    check_gps_mismatch,
    check_idempotency,
    check_not_received_window,
    check_otp_verified,
    check_ownership,
    check_partial_delivery,
    check_prior_claims,
    check_reason_has_rule,
    check_refund_cap,
    check_remedy_exists,
    check_request_valid,
    check_reshipment_reason,
    check_retry_rules,
    check_returned_to_origin,
    require_aware,
)

# Stage 2: hard-deny rules per action. Any reason here means DENY.
DENY_RULES: dict[ActionType, tuple[Rule, ...]] = {
    ActionType.REQUEST_REFUND: (
        check_refund_cap,
        check_cod_unpaid,
        check_duplicate_charge,
        check_not_received_window,
        check_partial_delivery,
        check_returned_to_origin,
        check_remedy_exists,
    ),
    ActionType.RETRY_FAILED_REFUND: (check_retry_rules, check_refund_cap, check_cod_unpaid),
    ActionType.REQUEST_RESHIPMENT: (
        check_not_received_window,
        check_partial_delivery,
        check_reshipment_reason,
        check_remedy_exists,
    ),
    ActionType.CREATE_COURIER_TICKET: (),
    ActionType.ESCALATE_TO_HUMAN: (),
}

# Stage 3: needs-approval rules per action. Any reason here means NEEDS_APPROVAL.
APPROVAL_RULES: dict[ActionType, tuple[Rule, ...]] = {
    ActionType.REQUEST_REFUND: (
        check_otp_verified,
        check_gps_mismatch,
        check_prior_claims,
        check_action_limit,
        check_customer_limit,
        check_reason_has_rule,
    ),
    ActionType.RETRY_FAILED_REFUND: (check_action_limit, check_customer_limit),
    ActionType.REQUEST_RESHIPMENT: (
        check_otp_verified,
        check_gps_mismatch,
        check_prior_claims,
        check_action_limit,
        check_customer_limit,
        check_reason_has_rule,
    ),
    ActionType.CREATE_COURIER_TICKET: (),
    ActionType.ESCALATE_TO_HUMAN: (check_escalation,),
}


def _gate_reasons(request: ActionRequest, evidence: Evidence) -> Reasons:
    """Stage 1: return the first failing gate check (valid, owner, not a repeat)."""
    reasons = check_request_valid(request)
    if not reasons:
        reasons = check_ownership(request, evidence)
    if not reasons:
        reasons = check_idempotency(request, evidence)
    return reasons


def _collect(
    rules: tuple[Rule, ...],
    request: ActionRequest,
    evidence: Evidence,
    config: PolicyConfig,
    now: datetime,
) -> Reasons:
    """Run every rule in the list and gather all their reason codes."""
    return tuple(code for rule in rules for code in rule(request, evidence, config, now))


def evaluate(
    request: ActionRequest,
    evidence: Evidence,
    config: PolicyConfig,
    now: datetime,
) -> GatewayDecision:
    """Decide what to do with a proposed action.

    Three stages, DENY beats NEEDS_APPROVAL beats EXECUTE:
    1. Gate checks (valid, owner, not a repeat): the first failure ends it as DENY.
    2. Hard-deny rules: all that apply are collected; any reason means DENY.
    3. Needs-approval rules: all that apply are collected; any reason means NEEDS_APPROVAL.
    If nothing fires, the result is EXECUTE with reason OK.

    Raises ValueError if `now` has no timezone.
    """
    require_aware(now, "now")
    key = request.idempotency_key()

    gate = _gate_reasons(request, evidence)
    if gate:
        return GatewayDecision(Decision.DENY, gate, key)

    action = ActionType(request.action_type)  # valid: stage 1 checked it

    denied = _collect(DENY_RULES[action], request, evidence, config, now)
    if denied:
        return GatewayDecision(Decision.DENY, denied, key)

    review = _collect(APPROVAL_RULES[action], request, evidence, config, now)
    if review:
        return GatewayDecision(Decision.NEEDS_APPROVAL, review, key)

    return GatewayDecision(Decision.EXECUTE, (ReasonCode.OK,), key)
