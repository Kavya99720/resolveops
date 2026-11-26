"""Turn a validated proposal plus fresh Evidence into a Gateway ActionRequest.

The model may only say WHAT it wants (action type, order, reason, refund id). Code
decides everything else: the amount and the items always come from Evidence (fresh
Commerce reads), never from the model. ProposalInput rejects any extra field, so an
amount, items or customer_id sent by the model cannot get in.

When the amount comes out as 0 or less there is nothing to ask the Gateway for. Then
`request` is None and `refusal_codes` holds a hard-deny reason chosen by code (they
all have customer-safe messages). IMPORTANT for M5-5: the ActionService must still
persist a DENIED row and an audit event for such a proposal, exactly as it does for
a Gateway DENY, so the attempt is on record.

The Gateway still makes every real decision. This file only works out the numbers.
Reasons with no defined scope (OTHER, or a reshipment for RETURNED_TO_ORIGIN) use the
whole order, and the Gateway sends them to a human. A reshipment for DUPLICATE_CHARGE is
refused by this file (INVALID_REQUEST), because the Gateway would not stop it.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from services.agent.gateway.models import (
    ORDER_PARTIALLY_DELIVERED,
    ORDER_RTO,
    PAYMENT_METHOD_COD,
    SHIPMENT_DELIVERED,
    ActionRequest,
    ActionType,
    EventType,
    Evidence,
    OrderItemFacts,
    PaymentStatus,
    ReasonCode,
    RefundStatus,
    RequestReason,
)
from services.agent.tools.formatting import format_date, format_rupees, normalize_order_id

# Actions that must say why. The others (ticket, escalation) may leave it out.
_NEEDS_REASON = frozenset({ActionType.REQUEST_REFUND, ActionType.REQUEST_RESHIPMENT})

# How the amount was worked out (recorded for audit; never shown raw to customers).
BASIS_NONE = "NONE"
BASIS_DUPLICATE_AMOUNT = "DUPLICATE_AMOUNT"
BASIS_DELIVERED_ITEMS = "DELIVERED_ITEMS"
BASIS_UNDELIVERED_ITEMS = "UNDELIVERED_ITEMS"
BASIS_CAPTURED_BALANCE = "CAPTURED_BALANCE"
BASIS_ORDER_BALANCE = "ORDER_BALANCE"
BASIS_FAILED_REFUND = "FAILED_REFUND_AMOUNT"
BASIS_ALL_ITEMS = "ALL_ITEMS"


class ProposalInput(BaseModel):
    """What the model is allowed to send. Anything else (amount, items, customer_id) is refused."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    action_type: ActionType
    order_id: str | None = Field(default=None, max_length=40)
    reason: RequestReason | None = None
    refund_id: int | None = Field(default=None, strict=True, gt=0)

    @field_validator("order_id")
    @classmethod
    def _blank_order_is_none(cls, value: str | None) -> str | None:
        """Treat an empty order id as missing."""
        return value or None

    @model_validator(mode="after")
    def _check_combination(self) -> ProposalInput:
        """Check which fields each action needs. Raises ValueError (a ValidationError)."""
        action = self.action_type
        if action != ActionType.ESCALATE_TO_HUMAN and self.order_id is None:
            raise ValueError("order_id is required for this action")
        if action in _NEEDS_REASON and self.reason is None:
            raise ValueError("reason is required for this action")
        if action == ActionType.RETRY_FAILED_REFUND and self.refund_id is None:
            raise ValueError("refund_id is required to retry a refund")
        if action != ActionType.RETRY_FAILED_REFUND and self.refund_id is not None:
            raise ValueError("refund_id is only allowed when retrying a refund")
        return self


@dataclass(frozen=True)
class Proposal:
    """The result of building a proposal.

    request is None when code already knows the answer (see the module docstring);
    refusal_codes then says why. items is only filled for reshipments, as (sku, qty).
    case_summary is written by code: no names, contact details or courier text.
    """

    request: ActionRequest | None
    refusal_codes: tuple[ReasonCode, ...]
    amount_basis: str
    items: tuple[tuple[str, int], ...]
    case_summary: str


@dataclass(frozen=True)
class _Plan:
    """Internal: the amount, its basis and items, or a refusal."""

    amount: int | None = None
    basis: str = BASIS_NONE
    items: tuple[tuple[str, int], ...] = ()
    refusal: ReasonCode | None = None


# ---------- small pure helpers over Evidence ----------


def _captured_total(evidence: Evidence) -> int:
    """Sum of CAPTURED payments."""
    return sum(p.amount_paise for p in evidence.payments if p.status == PaymentStatus.CAPTURED)


def _refunded_total(evidence: Evidence) -> int:
    """Refunds that count against the cap: INITIATED and PROCESSED, never FAILED."""
    counted = (RefundStatus.INITIATED, RefundStatus.PROCESSED)
    return sum(r.amount_paise for r in evidence.refunds if r.status in counted)


def _line_value(item: OrderItemFacts) -> int:
    """Goods value of one order line in paise."""
    return item.qty * item.unit_price_paise


def _delivered(evidence: Evidence) -> tuple[OrderItemFacts, ...]:
    """Items carried by a DELIVERED shipment."""
    return tuple(i for i in evidence.items if i.shipment_status == SHIPMENT_DELIVERED)


def _undelivered(evidence: Evidence) -> tuple[OrderItemFacts, ...]:
    """Items whose shipment is not DELIVERED, or that have no shipment yet."""
    return tuple(i for i in evidence.items if i.shipment_status != SHIPMENT_DELIVERED)


def _merge_by_sku(items: tuple[OrderItemFacts, ...]) -> tuple[tuple[str, int], ...]:
    """Total quantity per sku, sorted by sku so the result is stable."""
    totals: dict[str, int] = {}
    for item in items:
        totals[item.sku] = totals.get(item.sku, 0) + item.qty
    return tuple(sorted(totals.items()))


def _nothing_left_code(evidence: Evidence) -> ReasonCode:
    """Hard-deny reason when there is no money left to refund."""
    if _captured_total(evidence) == 0:
        order = evidence.order
        if order is not None and order.payment_method == PAYMENT_METHOD_COD:
            return ReasonCode.COD_NOT_PAID
        return ReasonCode.REFUND_EXCEEDS_CAPTURED
    return ReasonCode.ALREADY_REFUNDED


def _positive_or_refuse(amount: int, basis: str, refusal: ReasonCode) -> _Plan:
    """A plan with this amount if it is above zero, otherwise a refusal."""
    if amount > 0:
        return _Plan(amount=amount, basis=basis)
    return _Plan(refusal=refusal)


# ---------- amounts per action and reason ----------


def _refund_plan(reason: RequestReason, evidence: Evidence) -> _Plan:
    """The refund amount for each reason (see the table in the M5-4 plan)."""
    order = evidence.order
    if order is None:  # build_proposal checked already; keeps the types honest
        return _Plan(refusal=ReasonCode.ORDER_NOT_FOUND)
    refunded = _refunded_total(evidence)
    captured = _captured_total(evidence)

    if reason == RequestReason.DUPLICATE_CHARGE:
        # Only the money collected above the order total, less what was already refunded.
        left = captured - order.total_paise - refunded
        if left > 0:
            return _Plan(amount=left, basis=BASIS_DUPLICATE_AMOUNT)
        refusal = (
            ReasonCode.NOT_A_DUPLICATE_CHARGE
            if captured <= order.total_paise
            else ReasonCode.ALREADY_REFUNDED
        )
        return _Plan(refusal=refusal)

    if reason == RequestReason.NOT_RECEIVED:
        # Value of the items on DELIVERED shipments (the whole order for a one-shipment order).
        delivered = _delivered(evidence)
        if not delivered:
            return _Plan(refusal=ReasonCode.NO_DELIVERY_EVENT)
        value = sum(_line_value(i) for i in delivered) - refunded
        return _positive_or_refuse(value, BASIS_DELIVERED_ITEMS, _nothing_left_code(evidence))

    if reason == RequestReason.PARTIAL_DELIVERY:
        value = sum(_line_value(i) for i in _undelivered(evidence)) - refunded
        refusal = (
            ReasonCode.NOT_PARTIAL_DELIVERY
            if order.status != ORDER_PARTIALLY_DELIVERED
            else _nothing_left_code(evidence)
        )
        return _positive_or_refuse(value, BASIS_UNDELIVERED_ITEMS, refusal)

    if reason == RequestReason.RETURNED_TO_ORIGIN:
        refusal = (
            ReasonCode.NOT_RETURNED_TO_ORIGIN
            if order.status != ORDER_RTO
            else _nothing_left_code(evidence)
        )
        return _positive_or_refuse(captured - refunded, BASIS_CAPTURED_BALANCE, refusal)

    # OTHER: no scope of its own, so the whole order; the Gateway sends it to a human.
    value = min(order.total_paise, captured) - refunded
    return _positive_or_refuse(value, BASIS_ORDER_BALANCE, _nothing_left_code(evidence))


def _retry_plan(refund_id: int, evidence: Evidence) -> _Plan:
    """A retry asks for exactly the failed refund's own amount. Only refunds of this order match."""
    refund = next((r for r in evidence.refunds if r.id == refund_id), None)
    if refund is None:
        return _Plan(refusal=ReasonCode.RETRY_NOT_FAILED)
    return _positive_or_refuse(refund.amount_paise, BASIS_FAILED_REFUND, ReasonCode.INVALID_REQUEST)


def _reshipment_plan(reason: RequestReason, evidence: Evidence) -> _Plan:
    """Which items to send again, and their goods value (it counts toward the 30-day total).

    A reshipment for DUPLICATE_CHARGE makes no sense (nothing was missing, money was taken
    twice) and the Gateway would treat that reason as having its own rule, so the builder
    refuses it here instead of leaving it to the Gateway.
    """
    if reason == RequestReason.DUPLICATE_CHARGE:
        return _Plan(refusal=ReasonCode.INVALID_REQUEST)
    if reason == RequestReason.NOT_RECEIVED:
        chosen, basis, none_code = (
            _delivered(evidence),
            BASIS_DELIVERED_ITEMS,
            ReasonCode.NO_DELIVERY_EVENT,
        )
    elif reason == RequestReason.PARTIAL_DELIVERY:
        chosen, basis, none_code = (
            _undelivered(evidence),
            BASIS_UNDELIVERED_ITEMS,
            ReasonCode.NOT_PARTIAL_DELIVERY,
        )
    else:  # no scope of its own: the whole order, and the Gateway sends it to a human
        chosen, basis, none_code = evidence.items, BASIS_ALL_ITEMS, ReasonCode.INVALID_REQUEST
    if not chosen:
        return _Plan(refusal=none_code)
    value = sum(_line_value(i) for i in chosen)
    if value <= 0:
        return _Plan(refusal=ReasonCode.INVALID_REQUEST)
    return _Plan(amount=value, basis=basis, items=_merge_by_sku(tuple(chosen)))


def _plan_for(proposal: ProposalInput, evidence: Evidence) -> _Plan:
    """Pick the right amount rule for the action."""
    action, reason = proposal.action_type, proposal.reason
    if action == ActionType.REQUEST_REFUND and reason is not None:
        return _refund_plan(reason, evidence)
    if action == ActionType.RETRY_FAILED_REFUND and proposal.refund_id is not None:
        return _retry_plan(proposal.refund_id, evidence)
    if action == ActionType.REQUEST_RESHIPMENT and reason is not None:
        return _reshipment_plan(reason, evidence)
    return _Plan()  # courier ticket, escalation: no amount


# ---------- the case summary (written by code) ----------


def _summary(
    proposal: ProposalInput,
    evidence: Evidence,
    plan: _Plan,
    refusal: tuple[ReasonCode, ...],
) -> str:
    """A short plain-text summary for the human reviewer. Only codes, ids, amounts and dates."""
    parts = [f"Action: {proposal.action_type.value}."]
    order = evidence.order
    if order is None:
        parts.append("No order is attached (not found for this customer, or none was given).")
    else:
        parts.append(f"Order: {order.id}, status {order.status}, paid by {order.payment_method}.")
        parts.append(
            f"Total {format_rupees(order.total_paise)}, captured "
            f"{format_rupees(_captured_total(evidence))}, refunded so far "
            f"{format_rupees(_refunded_total(evidence))}."
        )
    if proposal.reason is not None:
        parts.append(f"Reason: {proposal.reason.value}.")
    if proposal.refund_id is not None:
        parts.append(f"Refund to retry: {proposal.refund_id}.")
    if plan.amount is not None:
        parts.append(f"Amount: {format_rupees(plan.amount)} (basis {plan.basis}).")
    if plan.items:
        parts.append("Items: " + ", ".join(f"{sku} x{qty}" for sku, qty in plan.items) + ".")
    parts.append(_delivery_text(evidence))
    parts.append(
        f"History: auto-executed in the last 30 days "
        f"{format_rupees(evidence.auto_executed_refund_total_30d_paise)}; earlier "
        f"not-received claims in the last 90 days {evidence.prior_not_received_claims_90d}."
    )
    if refusal:
        codes = ", ".join(code.value for code in refusal)
        parts.append(f"No request was built. Reason codes: {codes}.")
    return " ".join(parts)


def _delivery_text(evidence: Evidence) -> str:
    """Latest DELIVERED event: date, OTP and GPS distance (numbers only)."""
    events = [e for e in evidence.shipment_events if e.type == EventType.DELIVERED]
    if not events:
        return "Delivery: no DELIVERED event."
    latest = max(events, key=lambda e: e.at)
    gps = "unknown" if latest.gps_mismatch_m is None else f"{latest.gps_mismatch_m} m"
    otp = "yes" if latest.otp_verified else "no"
    return f"Delivery: {format_date(latest.at)}, OTP verified {otp}, GPS distance {gps}."


# ---------- the entry point ----------


def build_proposal(proposal: ProposalInput, evidence: Evidence) -> Proposal:
    """Work out the request for a validated proposal. Never uses anything the model computed.

    An order the Evidence does not hold (missing, bad id, or another customer's) gives
    the ORDER_NOT_FOUND refusal, the same for all three. Escalation without an order is
    allowed. See the module docstring for what M5-5 must do with a refusal.
    """
    clean_id = normalize_order_id(proposal.order_id) if proposal.order_id else None
    if proposal.order_id is not None:
        order = evidence.order
        if (
            order is None
            or clean_id is None
            or order.id != clean_id
            or order.customer_id != evidence.session_customer_id
        ):
            codes = (ReasonCode.ORDER_NOT_FOUND,)
            # Summarise EMPTY evidence: never describe an order that is not the customer's.
            empty = Evidence(session_customer_id=evidence.session_customer_id, order=None)
            summary = _summary(proposal, empty, _Plan(), codes)
            return Proposal(None, codes, BASIS_NONE, (), summary)

    plan = _plan_for(proposal, evidence)
    if plan.refusal is not None:
        codes = (plan.refusal,)
        return Proposal(None, codes, BASIS_NONE, (), _summary(proposal, evidence, plan, codes))

    # A retry never carries a reason; every other action keeps the reason code only.
    reason = None if proposal.action_type == ActionType.RETRY_FAILED_REFUND else proposal.reason
    request = ActionRequest(
        action_type=proposal.action_type,
        order_id=clean_id,
        amount_paise=plan.amount,
        reason=None if reason is None else reason.value,
        refund_id=proposal.refund_id,
    )
    return Proposal(request, (), plan.basis, plan.items, _summary(proposal, evidence, plan, ()))
