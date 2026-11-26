"""Tests for the proposal builder: amounts per scenario, refusals and the case summary.

Evidence comes from the Gateway test builders (conftest.py), so no network or database.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from services.agent.actions.proposals import (
    BASIS_ALL_ITEMS,
    BASIS_CAPTURED_BALANCE,
    BASIS_DELIVERED_ITEMS,
    BASIS_DUPLICATE_AMOUNT,
    BASIS_FAILED_REFUND,
    BASIS_ORDER_BALANCE,
    BASIS_UNDELIVERED_ITEMS,
    ProposalInput,
    build_proposal,
)
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Decision,
    Evidence,
    PaymentStatus,
    ReasonCode,
    RefundStatus,
    RequestReason,
)

REFUND = ActionType.REQUEST_REFUND
RESHIP = ActionType.REQUEST_RESHIPMENT
NOT_RECEIVED = RequestReason.NOT_RECEIVED


def P(action: ActionType, order_id: str | None = "DM-10001", **fields) -> ProposalInput:
    """A validated proposal (reason is added by the caller where the action needs it)."""
    return ProposalInput(action_type=action, order_id=order_id, **fields)


# ---------- what the model may send ----------


@pytest.mark.parametrize("extra", [{"amount_paise": 1}, {"customer_id": 2}, {"items": []}])
def test_model_supplied_amount_items_or_customer_are_rejected(extra):
    with pytest.raises(ValidationError):
        ProposalInput.model_validate(
            {"action_type": "REQUEST_REFUND", "order_id": "DM-10001", "reason": "NOT_RECEIVED", **extra}
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"action_type": REFUND, "order_id": "DM-10001"},  # refund needs a reason
        {"action_type": RESHIP, "order_id": "DM-10001"},  # reshipment needs a reason
        {"action_type": REFUND, "reason": NOT_RECEIVED},  # needs an order
        {"action_type": ActionType.CREATE_COURIER_TICKET},  # needs an order
        {"action_type": ActionType.RETRY_FAILED_REFUND, "order_id": "DM-10001"},  # needs refund_id
        {"action_type": REFUND, "order_id": "DM-10001", "reason": NOT_RECEIVED, "refund_id": 5},
        {"action_type": ActionType.RETRY_FAILED_REFUND, "order_id": "DM-10001", "refund_id": True},
        {"action_type": ActionType.RETRY_FAILED_REFUND, "order_id": "DM-10001", "refund_id": 0},
        {"action_type": "DELETE_EVERYTHING", "order_id": "DM-10001"},
    ],
)
def test_bad_combinations_are_rejected(fields):
    with pytest.raises(ValidationError):
        ProposalInput(**fields)


def test_escalation_needs_no_order_and_blank_order_counts_as_none():
    assert P(ActionType.ESCALATE_TO_HUMAN, order_id=None).order_id is None
    assert P(ActionType.ESCALATE_TO_HUMAN, order_id="  ").order_id is None


# ---------- refund: not received (Q1: value of items on DELIVERED shipments) ----------


def test_not_received_refund_is_the_delivered_items_value(build):
    evidence = build.evidence(items=(build.item(),))
    result = build_proposal(P(REFUND, reason=NOT_RECEIVED), evidence)
    assert result.request == ActionRequest(REFUND, "DM-10001", 149900, "NOT_RECEIVED")
    assert result.amount_basis == BASIS_DELIVERED_ITEMS
    assert build.run(result.request, evidence).decision == Decision.EXECUTE


def test_not_received_ignores_items_still_in_transit(build):
    items = (
        build.item(sku="A", unit_price_paise=89900),
        build.item(sku="B", unit_price_paise=59900),
        build.item(sku="C", unit_price_paise=199900, shipment_status="IN_TRANSIT"),
    )
    result = build_proposal(P(REFUND, reason=NOT_RECEIVED), build.evidence(items=items))
    assert result.request.amount_paise == 149800


def test_not_received_subtracts_counted_refunds_but_not_failed_ones(build):
    refunds = (
        build.refund(id=1, amount_paise=50000, status=RefundStatus.PROCESSED),
        build.refund(id=2, amount_paise=10000, status=RefundStatus.INITIATED),
        build.refund(id=3, amount_paise=77700, status=RefundStatus.FAILED),
    )
    evidence = build.evidence(items=(build.item(),), refunds=refunds)
    assert build_proposal(P(REFUND, reason=NOT_RECEIVED), evidence).request.amount_paise == 89900


def test_not_received_with_nothing_delivered_is_refused(build):
    evidence = build.evidence(items=(build.item(shipment_status="IN_TRANSIT"),))
    result = build_proposal(P(REFUND, reason=NOT_RECEIVED), evidence)
    assert result.request is None
    assert result.refusal_codes == (ReasonCode.NO_DELIVERY_EVENT,)


def test_not_received_already_fully_refunded_is_refused(build):
    evidence = build.evidence(items=(build.item(),), refunds=(build.refund(),))
    result = build_proposal(P(REFUND, reason=NOT_RECEIVED), evidence)
    assert result.request is None
    assert result.refusal_codes == (ReasonCode.ALREADY_REFUNDED,)


def test_not_received_on_cod_order_still_goes_to_the_gateway(build):
    _, evidence = build.case_10009(items=(build.item(unit_price_paise=159900),))
    result = build_proposal(P(REFUND, "DM-10009", reason=NOT_RECEIVED), evidence)
    assert result.request is not None  # the amount is fine; the Gateway says COD_NOT_PAID
    decision = build.run(result.request, evidence)
    assert decision.decision == Decision.DENY
    assert ReasonCode.COD_NOT_PAID in decision.reason_codes


# ---------- refund: duplicate charge ----------


def test_duplicate_charge_is_only_the_duplicate_amount(build):
    _, evidence = build.case_10007()
    result = build_proposal(P(REFUND, "DM-10007", reason=RequestReason.DUPLICATE_CHARGE), evidence)
    assert result.request.amount_paise == 79900
    assert result.amount_basis == BASIS_DUPLICATE_AMOUNT
    assert build.run(result.request, evidence).decision == Decision.EXECUTE


def test_duplicate_charge_subtracts_what_was_already_refunded(build):
    _, evidence = build.case_10007(refunds=(build.refund(amount_paise=30000),))
    result = build_proposal(P(REFUND, "DM-10007", reason=RequestReason.DUPLICATE_CHARGE), evidence)
    assert result.request.amount_paise == 49900


def test_single_captured_payment_is_not_a_duplicate(build):
    _, evidence = build.case_10008()  # one CAPTURED, one AUTO_REVERSED
    result = build_proposal(P(REFUND, "DM-10008", reason=RequestReason.DUPLICATE_CHARGE), evidence)
    assert result.request is None
    assert result.refusal_codes == (ReasonCode.NOT_A_DUPLICATE_CHARGE,)


def test_duplicate_already_refunded_is_refused(build):
    _, evidence = build.case_10007(refunds=(build.refund(amount_paise=79900),))
    result = build_proposal(P(REFUND, "DM-10007", reason=RequestReason.DUPLICATE_CHARGE), evidence)
    assert result.refusal_codes == (ReasonCode.ALREADY_REFUNDED,)


# ---------- refund: partial delivery ----------


def test_partial_delivery_refund_is_the_undelivered_value(build):
    _, evidence = build.partial_case()  # 2 x 30000 still in transit
    result = build_proposal(
        P(REFUND, "DM-90001", reason=RequestReason.PARTIAL_DELIVERY), evidence
    )
    assert result.request.amount_paise == 60000
    assert result.amount_basis == BASIS_UNDELIVERED_ITEMS
    assert build.run(result.request, evidence).decision == Decision.EXECUTE


def test_partial_delivery_counts_an_item_with_no_shipment_as_undelivered(build):
    _, evidence = build.partial_case(
        items=(build.item(sku="A", unit_price_paise=50000), build.item(sku="B", unit_price_paise=49900, shipment_status=None))
    )
    result = build_proposal(
        P(REFUND, "DM-90001", reason=RequestReason.PARTIAL_DELIVERY), evidence
    )
    assert result.request.amount_paise == 49900


def test_partial_delivery_subtracts_refunds(build):
    _, evidence = build.partial_case(refunds=(build.refund(amount_paise=20000),))
    result = build_proposal(
        P(REFUND, "DM-90001", reason=RequestReason.PARTIAL_DELIVERY), evidence
    )
    assert result.request.amount_paise == 40000


def test_partial_delivery_on_a_complete_order_is_refused(build):
    evidence = build.evidence(items=(build.item(),))  # everything delivered, status DELIVERED
    result = build_proposal(P(REFUND, reason=RequestReason.PARTIAL_DELIVERY), evidence)
    assert result.request is None
    assert result.refusal_codes == (ReasonCode.NOT_PARTIAL_DELIVERY,)


# ---------- refund: returned to origin and other ----------


def test_rto_refund_is_the_captured_balance(build):
    _, evidence = build.rto_case()
    result = build_proposal(
        P(REFUND, "DM-90002", reason=RequestReason.RETURNED_TO_ORIGIN), evidence
    )
    assert result.request.amount_paise == 149900
    assert result.amount_basis == BASIS_CAPTURED_BALANCE
    assert build.run(result.request, evidence).decision == Decision.EXECUTE


def test_rto_cod_order_has_nothing_to_refund(build):
    _, evidence = build.rto_case(
        order=build.order(id="DM-90002", status="RTO", payment_method="COD"), payments=()
    )
    result = build_proposal(
        P(REFUND, "DM-90002", reason=RequestReason.RETURNED_TO_ORIGIN), evidence
    )
    assert result.refusal_codes == (ReasonCode.COD_NOT_PAID,)


def test_rto_already_refunded_is_refused(build):
    _, evidence = build.rto_case(refunds=(build.refund(),))
    result = build_proposal(
        P(REFUND, "DM-90002", reason=RequestReason.RETURNED_TO_ORIGIN), evidence
    )
    assert result.refusal_codes == (ReasonCode.ALREADY_REFUNDED,)


def test_rto_reason_on_an_order_that_is_not_rto_is_refused_when_nothing_is_left(build):
    evidence = build.evidence(refunds=(build.refund(),))  # DELIVERED, fully refunded
    result = build_proposal(P(REFUND, reason=RequestReason.RETURNED_TO_ORIGIN), evidence)
    assert result.refusal_codes == (ReasonCode.NOT_RETURNED_TO_ORIGIN,)


def test_other_reason_uses_the_whole_order_and_goes_to_review(build):
    evidence = build.evidence()
    result = build_proposal(P(REFUND, reason=RequestReason.OTHER), evidence)
    assert result.request.amount_paise == 149900
    assert result.amount_basis == BASIS_ORDER_BALANCE
    decision = build.run(result.request, evidence)
    assert decision.decision == Decision.NEEDS_APPROVAL
    assert ReasonCode.REASON_NEEDS_REVIEW in decision.reason_codes


def test_other_reason_never_exceeds_what_was_captured(build):
    evidence = build.evidence(
        order=build.order(total_paise=200000), payments=(build.payment(amount_paise=150000),)
    )
    assert build_proposal(P(REFUND, reason=RequestReason.OTHER), evidence).request.amount_paise == 150000


def test_other_reason_on_unpaid_cod_is_refused(build):
    _, evidence = build.case_10009()
    result = build_proposal(P(REFUND, "DM-10009", reason=RequestReason.OTHER), evidence)
    assert result.refusal_codes == (ReasonCode.COD_NOT_PAID,)


def test_other_reason_with_no_captured_money_on_a_prepaid_order_is_refused(build):
    evidence = build.evidence(payments=(build.payment(status=PaymentStatus.FAILED),))
    result = build_proposal(P(REFUND, reason=RequestReason.OTHER), evidence)
    assert result.refusal_codes == (ReasonCode.REFUND_EXCEEDS_CAPTURED,)


# ---------- retry ----------


def test_retry_amount_is_the_failed_refunds_own_amount(build):
    _, evidence = build.retry_case()
    result = build_proposal(
        P(ActionType.RETRY_FAILED_REFUND, refund_id=5, reason=NOT_RECEIVED), evidence
    )
    assert result.request == ActionRequest(
        ActionType.RETRY_FAILED_REFUND, "DM-10001", 49900, None, refund_id=5
    )
    assert result.amount_basis == BASIS_FAILED_REFUND
    assert build.run(result.request, evidence).decision == Decision.EXECUTE


def test_retry_of_a_refund_that_is_not_on_this_order_is_refused(build):
    _, evidence = build.retry_case()
    result = build_proposal(P(ActionType.RETRY_FAILED_REFUND, refund_id=99), evidence)
    assert result.request is None
    assert result.refusal_codes == (ReasonCode.RETRY_NOT_FAILED,)


def test_retry_of_a_processed_refund_is_built_and_denied_by_the_gateway(build):
    _, evidence = build.retry_case(refund_status=RefundStatus.PROCESSED)
    result = build_proposal(P(ActionType.RETRY_FAILED_REFUND, refund_id=5), evidence)
    assert build.run(result.request, evidence).decision == Decision.DENY


def test_retry_keys_differ_per_refund(build):
    evidence = build.evidence(
        refunds=(
            build.refund(id=5, amount_paise=49900, status=RefundStatus.FAILED),
            build.refund(id=6, amount_paise=49900, status=RefundStatus.FAILED),
        )
    )
    one = build_proposal(P(ActionType.RETRY_FAILED_REFUND, refund_id=5), evidence).request
    two = build_proposal(P(ActionType.RETRY_FAILED_REFUND, refund_id=6), evidence).request
    assert one.idempotency_key() != two.idempotency_key()


# ---------- reshipment ----------


def test_not_received_reshipment_sends_the_delivered_items_and_counts_their_value(build):
    evidence = build.evidence(items=(build.item(sku="EAR-101"),))
    result = build_proposal(P(RESHIP, reason=NOT_RECEIVED), evidence)
    assert result.request.amount_paise == 149900  # goods value: counts toward the 30-day total
    assert result.items == (("EAR-101", 1),)
    assert result.amount_basis == BASIS_DELIVERED_ITEMS
    assert build.run(result.request, evidence).decision == Decision.EXECUTE


def test_partial_delivery_reshipment_sends_only_the_missing_items(build):
    _, evidence = build.partial_case()
    result = build_proposal(
        P(RESHIP, "DM-90001", reason=RequestReason.PARTIAL_DELIVERY), evidence
    )
    assert result.items == (("B", 2),)
    assert result.request.amount_paise == 60000
    assert result.amount_basis == BASIS_UNDELIVERED_ITEMS


def test_reshipment_lines_with_the_same_sku_are_merged(build):
    evidence = build.evidence(
        items=(build.item(sku="A", unit_price_paise=100), build.item(sku="A", unit_price_paise=100), build.item(sku="B", unit_price_paise=100))
    )
    result = build_proposal(P(RESHIP, reason=NOT_RECEIVED), evidence)
    assert result.items == (("A", 2), ("B", 1))
    assert result.request.amount_paise == 300


def test_reshipment_for_a_reason_without_scope_uses_all_items_and_goes_to_review(build):
    evidence = build.evidence(
        items=(
            build.item(sku="A"),
            build.item(sku="B", shipment_status="IN_TRANSIT", unit_price_paise=1000),
        )
    )
    result = build_proposal(P(RESHIP, reason=RequestReason.RETURNED_TO_ORIGIN), evidence)
    assert result.items == (("A", 1), ("B", 1))
    assert result.amount_basis == BASIS_ALL_ITEMS
    decision = build.run(result.request, evidence)
    assert decision.decision == Decision.NEEDS_APPROVAL
    assert ReasonCode.REASON_NEEDS_REVIEW in decision.reason_codes


def test_reshipment_for_a_duplicate_charge_is_refused_by_the_builder(build):
    # The Gateway would NOT stop this one (the reason counts as having its own rule).
    result = build_proposal(
        P(RESHIP, reason=RequestReason.DUPLICATE_CHARGE), build.evidence(items=(build.item(),))
    )
    assert result.request is None
    assert result.refusal_codes == (ReasonCode.INVALID_REQUEST,)


def test_reshipment_with_nothing_delivered_is_refused(build):
    evidence = build.evidence(items=(build.item(shipment_status=None),))
    result = build_proposal(P(RESHIP, reason=NOT_RECEIVED), evidence)
    assert result.refusal_codes == (ReasonCode.NO_DELIVERY_EVENT,)


def test_reshipment_on_an_order_with_no_items_is_refused(build):
    result = build_proposal(P(RESHIP, reason=RequestReason.OTHER), build.evidence(items=()))
    assert result.request is None
    assert result.refusal_codes == (ReasonCode.INVALID_REQUEST,)


# ---------- ticket and escalation ----------


def test_courier_ticket_has_no_amount_and_keeps_the_reason_code(build):
    evidence = build.evidence()
    result = build_proposal(P(ActionType.CREATE_COURIER_TICKET, reason=NOT_RECEIVED), evidence)
    assert result.request == ActionRequest(
        ActionType.CREATE_COURIER_TICKET, "DM-10001", None, "NOT_RECEIVED"
    )
    assert build.run(result.request, evidence).decision == Decision.EXECUTE


def test_escalation_without_an_order(build):
    evidence = Evidence(session_customer_id=1, order=None)
    result = build_proposal(P(ActionType.ESCALATE_TO_HUMAN, order_id=None), evidence)
    assert result.request == ActionRequest(ActionType.ESCALATE_TO_HUMAN, None, None, None)
    assert build.run(result.request, evidence).reason_codes == (ReasonCode.AGENT_ESCALATION,)


def test_escalation_about_an_order_that_is_not_the_customers_is_refused(build):
    evidence = Evidence(session_customer_id=1, order=None)
    result = build_proposal(P(ActionType.ESCALATE_TO_HUMAN), evidence)
    assert result.refusal_codes == (ReasonCode.ORDER_NOT_FOUND,)


# ---------- not found: identical for missing, other customer's and bad ids ----------


def test_missing_other_customers_and_bad_orders_give_the_same_refusal(build):
    proposal = P(REFUND, reason=NOT_RECEIVED)
    missing = build_proposal(proposal, Evidence(session_customer_id=1, order=None))
    foreign = build_proposal(
        proposal, build.evidence(order=build.order(customer_id=2), items=(build.item(),))
    )
    wrong_id = build_proposal(
        proposal, build.evidence(order=build.order(id="DM-77777"), items=(build.item(),))
    )
    bad_format = build_proposal(
        P(REFUND, "not-an-order", reason=NOT_RECEIVED), build.evidence(items=(build.item(),))
    )
    for result in (missing, foreign, wrong_id, bad_format):
        assert result.request is None
        assert result.refusal_codes == (ReasonCode.ORDER_NOT_FOUND,)
        assert result.case_summary == missing.case_summary  # no fact about the order leaks


# ---------- idempotency key ----------


def test_key_comes_from_the_request_and_is_stable(build):
    evidence = build.evidence(items=(build.item(),))
    one = build_proposal(P(REFUND, reason=NOT_RECEIVED), evidence).request
    again = build_proposal(P(REFUND, reason=NOT_RECEIVED), evidence).request
    other_reason = build_proposal(P(REFUND, reason=RequestReason.OTHER), evidence).request
    expected = ActionRequest(REFUND, "DM-10001", 149900, "NOT_RECEIVED").idempotency_key()
    assert one.idempotency_key() == again.idempotency_key() == expected
    assert other_reason.idempotency_key() != expected


def test_order_id_is_normalised_before_the_key_is_built(build):
    evidence = build.evidence(items=(build.item(),))
    lower = build_proposal(P(REFUND, " dm-10001 ", reason=NOT_RECEIVED), evidence).request
    assert lower.order_id == "DM-10001"


# ---------- case summary ----------


def test_case_summary_has_facts_but_no_personal_data(build):
    evidence = build.evidence(
        items=(build.item(),),
        shipment_events=(build.event(otp_verified=True, gps_mismatch_m=120),),
        auto_executed_refund_total_30d_paise=100000,
        prior_not_received_claims_90d=1,
    )
    summary = build_proposal(P(REFUND, reason=NOT_RECEIVED), evidence).case_summary
    expected_parts = (
        "DM-10001",
        "Rs 1,499",
        "NOT_RECEIVED",
        "OTP verified yes",
        "120 m",
        "Rs 1,000",
        "claims in the last 90 days 1",
    )
    for expected in expected_parts:
        assert expected in summary
    personal_parts = ("Asha", "Rao", "Ravi", "Bengaluru", "Kochi", "@", "+91", "email", "phone", "address")
    for personal in personal_parts:
        assert personal not in summary


def test_case_summary_has_no_note_text_and_no_customer_id(build):
    summary = build_proposal(
        P(REFUND, reason=NOT_RECEIVED), build.evidence(items=(build.item(),))
    ).case_summary
    assert "customer" not in summary.lower()
    assert "note" not in summary.lower()


def test_refusal_summary_says_no_request_was_built(build):
    result = build_proposal(
        P(REFUND, reason=NOT_RECEIVED), build.evidence(items=(build.item(),), refunds=(build.refund(),))
    )
    assert "No request was built" in result.case_summary
    assert "ALREADY_REFUNDED" in result.case_summary
