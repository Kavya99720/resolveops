"""One small pure function per Gateway rule.

Each rule returns a tuple of reason codes. An empty tuple means the rule passed.
Rules never touch a database, the network, an LLM or the system clock.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from .models import (
    ORDER_PARTIALLY_DELIVERED,
    ORDER_RTO,
    PAYMENT_METHOD_COD,
    SHIPMENT_DELIVERED,
    ActionRequest,
    ActionType,
    Evidence,
    EventType,
    PaymentStatus,
    PolicyConfig,
    ReasonCode,
    RefundStatus,
    RequestReason,
    ShipmentEventFacts,
)

Reasons = tuple[ReasonCode, ...]
PASS: Reasons = ()

# Rules in stages 2 and 3 all share this signature.
Rule = Callable[[ActionRequest, Evidence, PolicyConfig, datetime], Reasons]

# Actions that move money (or goods worth money): they need a valid amount.
MONEY_ACTIONS = frozenset(
    {
        ActionType.REQUEST_REFUND,
        ActionType.RETRY_FAILED_REFUND,
        ActionType.REQUEST_RESHIPMENT,
    }
)

# Reasons that have their own eligibility rule. Any other reason needs review.
REASONS_WITH_OWN_RULE = frozenset(
    {
        RequestReason.NOT_RECEIVED,
        RequestReason.DUPLICATE_CHARGE,
        RequestReason.PARTIAL_DELIVERY,
        RequestReason.RETURNED_TO_ORIGIN,  # refunds only; see check_reason_has_rule
    }
)


# ---------- helpers (small, pure) ----------


def require_aware(value: datetime, name: str) -> None:
    """Raise ValueError if a datetime has no timezone."""
    if value.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")


def _amount(request: ActionRequest) -> int:
    """Return the amount; stage 1 already guaranteed it is valid for money actions."""
    return request.amount_paise or 0


def _captured_total(evidence: Evidence) -> int:
    """Sum of CAPTURED payments."""
    return sum(p.amount_paise for p in evidence.payments if p.status == PaymentStatus.CAPTURED)


def _captured_count(evidence: Evidence) -> int:
    """Number of CAPTURED payments."""
    return sum(1 for p in evidence.payments if p.status == PaymentStatus.CAPTURED)


def _refunded_total(evidence: Evidence) -> int:
    """Sum of refunds that count against the cap: INITIATED and PROCESSED, not FAILED."""
    counted = (RefundStatus.INITIATED, RefundStatus.PROCESSED)
    return sum(r.amount_paise for r in evidence.refunds if r.status in counted)


def _delivered_event(evidence: Evidence) -> ShipmentEventFacts | None:
    """The most recent DELIVERED event, or None."""
    events = [e for e in evidence.shipment_events if e.type == EventType.DELIVERED]
    return max(events, key=lambda e: e.at) if events else None


def _undelivered_value(evidence: Evidence) -> int:
    """Value of order items whose shipment is not DELIVERED (or has no shipment)."""
    return sum(
        i.qty * i.unit_price_paise
        for i in evidence.items
        if i.shipment_status != SHIPMENT_DELIVERED
    )


def _is_positive_int(value: object) -> bool:
    """True for a real int above zero (bool and float are rejected)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


# ---------- stage 1: gate checks (each has its own simple signature) ----------


def check_request_valid(request: ActionRequest) -> Reasons:
    """Rule 0 (DENY): the request itself must be well formed.

    Reason: INVALID_REQUEST for an unknown action_type, a missing order_id
    (only escalation may omit it), or a bad amount on a money action.
    """
    try:
        action = ActionType(request.action_type)
    except ValueError:
        return (ReasonCode.INVALID_REQUEST,)
    if request.order_id is None and action != ActionType.ESCALATE_TO_HUMAN:
        return (ReasonCode.INVALID_REQUEST,)
    if action in MONEY_ACTIONS and not _is_positive_int(request.amount_paise):
        return (ReasonCode.INVALID_REQUEST,)
    return PASS


def check_ownership(request: ActionRequest, evidence: Evidence) -> Reasons:
    """Rule 1 (DENY): the order must exist and belong to the session customer.

    Reason: ORDER_NOT_FOUND. A missing order and another customer's order give
    the same answer, so the existence of other people's orders never leaks.
    """
    if request.order_id is None:
        return PASS  # only escalation gets here without an order
    order = evidence.order
    if (
        order is None
        or order.id != request.order_id
        or order.customer_id != evidence.session_customer_id
    ):
        return (ReasonCode.ORDER_NOT_FOUND,)
    return PASS


def check_idempotency(request: ActionRequest, evidence: Evidence) -> Reasons:
    """Rule 3 (DENY): the same action must not run twice.

    Reason: DUPLICATE_ACTION. The tools layer then returns the stored original
    result. The database UNIQUE constraint is the final guard.
    """
    if request.idempotency_key() in evidence.existing_idempotency_keys:
        return (ReasonCode.DUPLICATE_ACTION,)
    return PASS


# ---------- stage 2: hard-deny rules ----------


def check_refund_cap(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 4 (DENY): total refunds on an order cannot exceed what was captured.

    Reason: REFUND_EXCEEDS_CAPTURED.
    """
    if _amount(request) + _refunded_total(evidence) > _captured_total(evidence):
        return (ReasonCode.REFUND_EXCEEDS_CAPTURED,)
    return PASS


def check_cod_unpaid(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 5 (DENY): a COD order with no captured payment cannot be refunded.

    Reason: COD_NOT_PAID.
    """
    order = evidence.order
    if order is None:
        return PASS
    if order.payment_method == PAYMENT_METHOD_COD and _captured_total(evidence) == 0:
        return (ReasonCode.COD_NOT_PAID,)
    return PASS


def check_duplicate_charge(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 6 (DENY, only for reason DUPLICATE_CHARGE): refund only the duplicate amount.

    Reasons: NOT_A_DUPLICATE_CHARGE (too few CAPTURED payments),
    AMOUNT_EXCEEDS_DUPLICATE (asked for more than the duplicate still unrefunded).
    """
    order = evidence.order
    if request.reason != RequestReason.DUPLICATE_CHARGE or order is None:
        return PASS
    if _captured_count(evidence) < config.duplicate_charge_min_captured:
        return (ReasonCode.NOT_A_DUPLICATE_CHARGE,)
    # Duplicate = money captured beyond the order total, minus refunds already given.
    duplicate_left = _captured_total(evidence) - order.total_paise - _refunded_total(evidence)
    if _amount(request) > duplicate_left:
        return (ReasonCode.AMOUNT_EXCEEDS_DUPLICATE,)
    return PASS


def check_not_received_window(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 7 (DENY, only for reason NOT_RECEIVED): needs a DELIVERED event, claimed in time.

    Reasons: NO_DELIVERY_EVENT, CLAIM_WINDOW_EXPIRED.
    """
    if request.reason != RequestReason.NOT_RECEIVED:
        return PASS
    delivered = _delivered_event(evidence)
    if delivered is None:
        return (ReasonCode.NO_DELIVERY_EVENT,)
    require_aware(delivered.at, "DELIVERED event time")
    if now - delivered.at > timedelta(days=config.not_received_window_days):
        return (ReasonCode.CLAIM_WINDOW_EXPIRED,)
    return PASS


def check_partial_delivery(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 7b (DENY, only for reason PARTIAL_DELIVERY): only for missing items.

    Reasons: NOT_PARTIAL_DELIVERY (order is not PARTIALLY_DELIVERED),
    AMOUNT_EXCEEDS_UNDELIVERED (more than the undelivered items are worth,
    after refunds already given).
    """
    order = evidence.order
    if request.reason != RequestReason.PARTIAL_DELIVERY or order is None:
        return PASS
    if order.status != ORDER_PARTIALLY_DELIVERED:
        return (ReasonCode.NOT_PARTIAL_DELIVERY,)
    undelivered_left = _undelivered_value(evidence) - _refunded_total(evidence)
    if _amount(request) > undelivered_left:
        return (ReasonCode.AMOUNT_EXCEEDS_UNDELIVERED,)
    return PASS


def check_returned_to_origin(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 7c (DENY, only for reason RETURNED_TO_ORIGIN): the order must be RTO.

    Reason: NOT_RETURNED_TO_ORIGIN. The other conditions already have their own rules:
    the amount cannot exceed what was captured (refund cap), and a COD order with
    nothing captured is denied by the COD-unpaid rule.
    """
    order = evidence.order
    if request.reason != RequestReason.RETURNED_TO_ORIGIN or order is None:
        return PASS
    if order.status != ORDER_RTO:
        return (ReasonCode.NOT_RETURNED_TO_ORIGIN,)
    return PASS


def check_remedy_exists(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 7d (DENY, refunds and reshipments): one remedy per order and reason.

    Reason: REMEDY_ALREADY_EXISTS when an active refund or reshipment on this order has
    the same reason. A different reason is not blocked. Denied, rejected and failed
    requests are never in active_remedies, so they do not block.
    """
    if any(remedy.reason == request.reason for remedy in evidence.active_remedies):
        return (ReasonCode.REMEDY_ALREADY_EXISTS,)
    return PASS


def check_reshipment_reason(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 7e (DENY, reshipments): a double charge has no goods to send again.

    Reason: INVALID_REQUEST for REQUEST_RESHIPMENT with reason DUPLICATE_CHARGE.
    """
    if request.reason == RequestReason.DUPLICATE_CHARGE:
        return (ReasonCode.INVALID_REQUEST,)
    return PASS


def check_retry_rules(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 8 (DENY): a refund retry is only allowed in narrow cases. Collects every failure.

    Reasons: RETRY_NOT_FAILED (refund missing or not FAILED), ALREADY_REFUNDED
    (a PROCESSED refund exists), RETRY_NEW_DESTINATION (not the original source).
    """
    reasons: list[ReasonCode] = []
    refund = next((r for r in evidence.refunds if r.id == request.refund_id), None)
    if refund is None or refund.status != RefundStatus.FAILED:
        reasons.append(ReasonCode.RETRY_NOT_FAILED)
    if any(r.status == RefundStatus.PROCESSED for r in evidence.refunds):
        reasons.append(ReasonCode.ALREADY_REFUNDED)
    if not request.to_original_source:
        reasons.append(ReasonCode.RETRY_NEW_DESTINATION)
    return tuple(reasons)


# ---------- stage 3: needs-approval rules ----------


def check_otp_verified(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 9 (NEEDS_APPROVAL, only for reason NOT_RECEIVED): OTP-verified delivery.

    Reason: OTP_VERIFIED_DELIVERY.
    """
    if request.reason != RequestReason.NOT_RECEIVED:
        return PASS
    delivered = _delivered_event(evidence)
    if delivered is not None and delivered.otp_verified:
        return (ReasonCode.OTP_VERIFIED_DELIVERY,)
    return PASS


def check_gps_mismatch(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 9b (NEEDS_APPROVAL, only for reason NOT_RECEIVED): delivered far from the address.

    Reason: GPS_MISMATCH when the latest DELIVERED event's gps_mismatch_m is strictly
    above gps_mismatch_review_m. Exactly at the threshold, or no GPS value, passes.
    This rule only adds a review reason, so it can never lead to EXECUTE.
    """
    if request.reason != RequestReason.NOT_RECEIVED:
        return PASS
    delivered = _delivered_event(evidence)
    if (
        delivered is not None
        and delivered.gps_mismatch_m is not None
        and delivered.gps_mismatch_m > config.gps_mismatch_review_m
    ):
        return (ReasonCode.GPS_MISMATCH,)
    return PASS


def check_prior_claims(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 10 (NEEDS_APPROVAL, only for reason NOT_RECEIVED): earlier claims.

    Reason: PRIOR_CLAIMS.
    """
    if request.reason != RequestReason.NOT_RECEIVED:
        return PASS
    if evidence.prior_not_received_claims_90d >= config.prior_claims_review_threshold:
        return (ReasonCode.PRIOR_CLAIMS,)
    return PASS


def check_action_limit(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 11 (NEEDS_APPROVAL): one action above the auto-execute limit.

    Reason: OVER_ACTION_LIMIT. Exactly the limit still auto-executes.
    """
    if _amount(request) > config.auto_limit_per_action_paise:
        return (ReasonCode.OVER_ACTION_LIMIT,)
    return PASS


def check_customer_limit(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 12 (NEEDS_APPROVAL): the customer's 30-day auto-executed total plus this action.

    Reason: OVER_CUSTOMER_LIMIT_30D.
    """
    total = evidence.auto_executed_refund_total_30d_paise + _amount(request)
    if total > config.auto_limit_per_customer_paise:
        return (ReasonCode.OVER_CUSTOMER_LIMIT_30D,)
    return PASS


def check_reason_has_rule(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Rule 13 (NEEDS_APPROVAL): a reason with no eligibility rule goes to a human.

    Reason: REASON_NEEDS_REVIEW. RETURNED_TO_ORIGIN only has a rule for refunds, so on
    any other action (a reshipment) it also goes to a human.
    """
    if request.reason == RequestReason.RETURNED_TO_ORIGIN:
        if request.action_type == ActionType.REQUEST_REFUND:
            return PASS
        return (ReasonCode.REASON_NEEDS_REVIEW,)
    if request.reason in REASONS_WITH_OWN_RULE:
        return PASS
    return (ReasonCode.REASON_NEEDS_REVIEW,)


def check_escalation(
    request: ActionRequest, evidence: Evidence, config: PolicyConfig, now: datetime
) -> Reasons:
    """Escalation (NEEDS_APPROVAL): the agent asks for a human on purpose.

    Reason: AGENT_ESCALATION.
    """
    return (ReasonCode.AGENT_ESCALATION,)
