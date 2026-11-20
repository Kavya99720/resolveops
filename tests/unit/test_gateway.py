"""Unit tests for the Action Gateway (pure code, no database, no network)."""

from __future__ import annotations

from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone

import pytest

from services.agent.gateway.gateway import evaluate
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Decision as D,
    Evidence,
    EventType,
    GatewayDecision,
    ReasonCode as R,
    RefundStatus,
    RequestReason,
)

# Same values as in conftest.py (conftest holds the builders; keep these in sync).
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
OTHER_CUSTOMER_ID = 2


# ---------- Stage 1: gate checks ----------


class TestRequestValid:
    """Rule 0: the request itself must be well formed (INVALID_REQUEST)."""

    def test_unknown_action_is_invalid(self, build):
        d = build.run(build.request(action_type="DELETE_EVERYTHING"), build.evidence())
        assert (d.decision, d.reason_codes) == (D.DENY, (R.INVALID_REQUEST,))

    def test_bool_amount_rejected(self, build):
        d = build.run(build.request(amount_paise=True), build.evidence())
        assert d.reason_codes == (R.INVALID_REQUEST,)

    def test_float_amount_rejected(self, build):
        d = build.run(build.request(amount_paise=1499.0), build.evidence())
        assert d.reason_codes == (R.INVALID_REQUEST,)

    @pytest.mark.parametrize("amount", [0, -1])
    def test_zero_and_negative_amount_rejected(self, build, amount):
        d = build.run(build.request(amount_paise=amount), build.evidence())
        assert d.reason_codes == (R.INVALID_REQUEST,)

    def test_missing_amount_rejected_for_refund(self, build):
        d = build.run(build.request(amount_paise=None), build.evidence())
        assert d.reason_codes == (R.INVALID_REQUEST,)

    def test_missing_order_rejected_for_refund(self, build):
        d = build.run(build.request(order_id=None), build.evidence())
        assert d.reason_codes == (R.INVALID_REQUEST,)

    def test_courier_ticket_needs_no_amount(self, build):
        request = build.request(
            action_type=ActionType.CREATE_COURIER_TICKET, amount_paise=None, reason=None
        )
        d = build.run(request, build.evidence())
        assert d.decision == D.EXECUTE


class TestOwnership:
    """Rule 1: the order must belong to the session customer (ORDER_NOT_FOUND)."""

    def test_own_order_passes_ownership(self, build):
        d = build.run(*build.case_10001())
        assert R.ORDER_NOT_FOUND not in d.reason_codes

    def test_other_customers_order_is_not_found(self, build):
        evidence = build.evidence(order=build.order(customer_id=OTHER_CUSTOMER_ID))
        d = build.run(build.request(), evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.ORDER_NOT_FOUND,))

    def test_missing_order_is_not_found(self, build):
        d = build.run(build.request(), build.evidence(order=None))
        assert (d.decision, d.reason_codes) == (D.DENY, (R.ORDER_NOT_FOUND,))

    def test_wrong_order_id_in_evidence_is_not_found(self, build):
        evidence = build.evidence(order=build.order(id="DM-99999"))
        d = build.run(build.request(), evidence)
        assert d.reason_codes == (R.ORDER_NOT_FOUND,)

    def test_other_customer_and_missing_order_identical(self, build):
        request = build.request()
        other = build.evidence(order=build.order(customer_id=OTHER_CUSTOMER_ID))
        missing = build.evidence(order=None)
        assert build.run(request, other) == build.run(request, missing)

    def test_decision_carries_no_order_data(self):
        names = [f.name for f in fields(GatewayDecision)]
        assert names == ["decision", "reason_codes", "idempotency_key"]


class TestIdempotency:
    """Rule 3: the same action must not run twice (DUPLICATE_ACTION)."""

    def test_new_action_is_not_duplicate(self, build):
        evidence = build.evidence(existing_idempotency_keys=frozenset({"other-key"}))
        d = build.run(build.request(), evidence)
        assert R.DUPLICATE_ACTION not in d.reason_codes

    def test_repeated_action_is_duplicate(self, build):
        request = build.request()
        evidence = build.evidence(
            existing_idempotency_keys=frozenset({request.idempotency_key()})
        )
        d = build.run(request, evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.DUPLICATE_ACTION,))

    def test_ownership_checked_before_duplicate(self, build):
        request = build.request()
        evidence = build.evidence(
            order=build.order(customer_id=OTHER_CUSTOMER_ID),
            existing_idempotency_keys=frozenset({request.idempotency_key()}),
        )
        d = build.run(request, evidence)
        assert d.reason_codes == (R.ORDER_NOT_FOUND,)

    def test_key_is_stable(self, build):
        assert build.request().idempotency_key() == build.request().idempotency_key()

    @pytest.mark.parametrize(
        "change",
        [
            {"order_id": "DM-10002"},
            {"action_type": ActionType.REQUEST_RESHIPMENT},
            {"reason": RequestReason.OTHER},
            {"amount_paise": 1},
        ],
    )
    def test_key_changes_with_each_part(self, build, change):
        assert build.request(**change).idempotency_key() != (
            build.request().idempotency_key()
        )


# ---------- Stage 2: hard-deny rules ----------


class TestRefundCap:
    """Rule 4: refunds on an order cannot exceed what was captured (REFUND_EXCEEDS_CAPTURED)."""

    def test_refund_up_to_captured_is_allowed(self, build):
        evidence = build.evidence(refunds=(build.refund(amount_paise=100000),))
        d = build.run(build.request(amount_paise=49900), evidence)
        assert d.decision == D.EXECUTE

    def test_refund_over_captured_denied(self, build):
        evidence = build.evidence(refunds=(build.refund(amount_paise=100000),))
        d = build.run(build.request(amount_paise=49901), evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.REFUND_EXCEEDS_CAPTURED,))

    def test_initiated_refund_counts_toward_cap(self, build):
        refund = build.refund(amount_paise=100000, status=RefundStatus.INITIATED)
        d = build.run(build.request(amount_paise=49901), build.evidence(refunds=(refund,)))
        assert R.REFUND_EXCEEDS_CAPTURED in d.reason_codes

    def test_failed_refund_does_not_count_toward_cap(self, build):
        refund = build.refund(amount_paise=100000, status=RefundStatus.FAILED)
        d = build.run(build.request(), build.evidence(refunds=(refund,)))
        assert d.decision == D.EXECUTE


class TestCodUnpaid:
    """Rule 5: a COD order with no captured payment cannot be refunded (COD_NOT_PAID)."""

    def test_cod_unpaid_refund_denied(self, build):
        d = build.run(*build.case_10009())
        assert (d.decision, R.COD_NOT_PAID in d.reason_codes) == (D.DENY, True)

    def test_cod_with_captured_payment_allowed(self, build):
        evidence = build.evidence(order=build.order(payment_method="COD"))
        d = build.run(build.request(), evidence)
        assert d.decision == D.EXECUTE


class TestDuplicateCharge:
    """Rule 6: only the duplicate amount, only with 2+ CAPTURED (NOT_A_DUPLICATE_CHARGE, AMOUNT_EXCEEDS_DUPLICATE)."""

    def test_double_charge_refunds_duplicate_only(self, build):
        d = build.run(*build.case_10007())
        assert (d.decision, d.reason_codes) == (D.EXECUTE, (R.OK,))

    def test_double_charge_over_duplicate_denied(self, build):
        request, evidence = build.case_10007()
        d = build.run(replace(request, amount_paise=79901), evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.AMOUNT_EXCEEDS_DUPLICATE,))

    def test_captured_plus_auto_reversed_not_duplicate(self, build):
        d = build.run(*build.case_10008())
        assert (d.decision, d.reason_codes) == (D.DENY, (R.NOT_A_DUPLICATE_CHARGE,))

    def test_single_payment_not_duplicate(self, build):
        request = build.request(amount_paise=1000, reason=RequestReason.DUPLICATE_CHARGE)
        d = build.run(request, build.evidence())
        assert d.reason_codes == (R.NOT_A_DUPLICATE_CHARGE,)

    def test_duplicate_already_refunded_denied(self, build):
        request, evidence = build.case_10007(
            refunds=(build.refund(amount_paise=79900),)
        )
        d = build.run(replace(request, amount_paise=1), evidence)
        assert d.reason_codes == (R.AMOUNT_EXCEEDS_DUPLICATE,)

    def test_duplicate_rule_ignored_for_other_reasons(self, build):
        request, evidence = build.case_10008()
        d = build.run(replace(request, reason=RequestReason.NOT_RECEIVED), evidence)
        assert R.NOT_A_DUPLICATE_CHARGE not in d.reason_codes


class TestNotReceivedWindow:
    """Rule 7: needs a DELIVERED event and a claim in time (NO_DELIVERY_EVENT, CLAIM_WINDOW_EXPIRED)."""

    def test_not_received_without_delivery_event_denied(self, build):
        events = (build.event(type=EventType.IN_TRANSIT),)
        d = build.run(build.request(), build.evidence(shipment_events=events))
        assert (d.decision, d.reason_codes) == (D.DENY, (R.NO_DELIVERY_EVENT,))

    def test_claim_exactly_7_days_allowed(self, build):
        events = (build.event(at=NOW - timedelta(days=7)),)
        d = build.run(build.request(), build.evidence(shipment_events=events))
        assert d.decision == D.EXECUTE

    def test_claim_7_days_plus_one_second_denied(self, build):
        events = (build.event(at=NOW - timedelta(days=7, seconds=1)),)
        d = build.run(build.request(), build.evidence(shipment_events=events))
        assert (d.decision, d.reason_codes) == (D.DENY, (R.CLAIM_WINDOW_EXPIRED,))

    def test_latest_delivered_event_is_used(self, build):
        events = (
            build.event(at=NOW - timedelta(days=30)),
            build.event(at=NOW - timedelta(days=1)),
        )
        d = build.run(build.request(), build.evidence(shipment_events=events))
        assert d.decision == D.EXECUTE

    def test_window_ignored_for_other_reasons(self, build):
        events = (build.event(at=NOW - timedelta(days=30)),)
        d = build.run(*build.case_10007(shipment_events=events))
        assert d.decision == D.EXECUTE


class TestPartialDelivery:
    """Rule 7b: only for missing items (NOT_PARTIAL_DELIVERY, AMOUNT_EXCEEDS_UNDELIVERED)."""

    def test_up_to_undelivered_value_allowed(self, build):
        d = build.run(*build.partial_case())
        assert d.decision == D.EXECUTE

    def test_over_undelivered_value_denied(self, build):
        request, evidence = build.partial_case()
        d = build.run(replace(request, amount_paise=60001), evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.AMOUNT_EXCEEDS_UNDELIVERED,))

    def test_remainder_after_earlier_refund_allowed(self, build):
        request, evidence = build.partial_case(
            refunds=(build.refund(amount_paise=30000),)
        )
        d = build.run(replace(request, amount_paise=30000), evidence)
        assert d.decision == D.EXECUTE

    def test_one_paisa_over_remainder_denied(self, build):
        request, evidence = build.partial_case(
            refunds=(build.refund(amount_paise=30000),)
        )
        d = build.run(replace(request, amount_paise=30001), evidence)
        assert d.reason_codes == (R.AMOUNT_EXCEEDS_UNDELIVERED,)

    def test_item_without_shipment_counts_as_undelivered(self, build):
        items = (
            build.item(sku="A", unit_price_paise=50000),
            build.item(sku="B", unit_price_paise=30000, shipment_status=None),
        )
        request, evidence = build.partial_case(items=items)
        d = build.run(replace(request, amount_paise=30000), evidence)
        assert d.decision == D.EXECUTE

    def test_wrong_order_status_denied(self, build):
        request, evidence = build.partial_case()
        evidence = replace(evidence, order=replace(evidence.order, status="DELIVERED"))
        d = build.run(request, evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.NOT_PARTIAL_DELIVERY,))


class TestRetryRules:
    """Rule 8: retry only a FAILED refund, to the original source (RETRY_NOT_FAILED, ALREADY_REFUNDED, RETRY_NEW_DESTINATION)."""

    def test_retry_failed_refund_allowed(self, build):
        d = build.run(*build.retry_case())
        assert (d.decision, d.reason_codes) == (D.EXECUTE, (R.OK,))

    def test_retry_processed_refund_denied(self, build):
        d = build.run(*build.retry_case(refund_status=RefundStatus.PROCESSED))
        assert (d.decision, R.RETRY_NOT_FAILED in d.reason_codes) == (D.DENY, True)

    def test_retry_initiated_refund_denied(self, build):
        d = build.run(*build.retry_case(refund_status=RefundStatus.INITIATED))
        assert R.RETRY_NOT_FAILED in d.reason_codes

    def test_retry_unknown_refund_denied(self, build):
        request, evidence = build.retry_case()
        d = build.run(replace(request, refund_id=999), evidence)
        assert R.RETRY_NOT_FAILED in d.reason_codes

    def test_retry_when_other_refund_processed_denied(self, build):
        other = build.refund(id=6, amount_paise=10000, status=RefundStatus.PROCESSED)
        request, evidence = build.retry_case()
        evidence = replace(evidence, refunds=evidence.refunds + (other,))
        d = build.run(request, evidence)
        assert R.ALREADY_REFUNDED in d.reason_codes

    def test_retry_to_new_destination_denied(self, build):
        request, evidence = build.retry_case()
        d = build.run(replace(request, to_original_source=False), evidence)
        assert R.RETRY_NEW_DESTINATION in d.reason_codes

    def test_retry_collects_all_deny_reasons(self, build):
        request, evidence = build.retry_case(refund_status=RefundStatus.PROCESSED)
        d = build.run(replace(request, to_original_source=False), evidence)
        assert set(d.reason_codes) == {
            R.RETRY_NOT_FAILED,
            R.ALREADY_REFUNDED,
            R.RETRY_NEW_DESTINATION,
        }


# ---------- Stage 3: needs-approval rules ----------


class TestAmountLimits:
    """Rules 11 and 12: auto limits (OVER_ACTION_LIMIT, OVER_CUSTOMER_LIMIT_30D)."""

    def test_dm_10001_executes(self, build):
        d = build.run(*build.case_10001())
        assert (d.decision, d.reason_codes) == (D.EXECUTE, (R.OK,))

    def test_dm_10002_needs_approval_over_limit(self, build):
        d = build.run(*build.case_10002())
        assert (d.decision, R.OVER_ACTION_LIMIT in d.reason_codes) == (
            D.NEEDS_APPROVAL,
            True,
        )

    def test_exactly_200000_executes(self, build):
        d = build.run(build.request(amount_paise=200000), build.paid(200000))
        assert d.decision == D.EXECUTE

    def test_200001_needs_approval(self, build):
        d = build.run(build.request(amount_paise=200001), build.paid(200001))
        assert (d.decision, R.OVER_ACTION_LIMIT in d.reason_codes) == (
            D.NEEDS_APPROVAL,
            True,
        )

    def test_customer_total_exactly_500000_executes(self, build):
        evidence = build.paid(200000, auto_executed_refund_total_30d_paise=300000)
        d = build.run(build.request(amount_paise=200000), evidence)
        assert d.decision == D.EXECUTE

    def test_customer_total_over_500000_needs_approval(self, build):
        evidence = build.paid(200000, auto_executed_refund_total_30d_paise=300001)
        d = build.run(build.request(amount_paise=200000), evidence)
        assert (d.decision, d.reason_codes) == (
            D.NEEDS_APPROVAL,
            (R.OVER_CUSTOMER_LIMIT_30D,),
        )


class TestOtpAndPriorClaims:
    """Rules 9 and 10: human review for NOT_RECEIVED (OTP_VERIFIED_DELIVERY, PRIOR_CLAIMS)."""

    def test_otp_verified_needs_approval(self, build):
        events = (build.event(otp_verified=True),)
        d = build.run(*build.case_10001(shipment_events=events))
        assert (d.decision, d.reason_codes) == (
            D.NEEDS_APPROVAL,
            (R.OTP_VERIFIED_DELIVERY,),
        )

    def test_otp_ignored_for_other_reasons(self, build):
        events = (build.event(otp_verified=True),)
        d = build.run(*build.case_10007(shipment_events=events))
        assert d.decision == D.EXECUTE

    def test_one_prior_claim_needs_approval(self, build):
        d = build.run(*build.case_10001(prior_not_received_claims_90d=1))
        assert (d.decision, d.reason_codes) == (D.NEEDS_APPROVAL, (R.PRIOR_CLAIMS,))

    def test_zero_prior_claims_passes(self, build):
        d = build.run(*build.case_10001(prior_not_received_claims_90d=0))
        assert R.PRIOR_CLAIMS not in d.reason_codes

    def test_prior_claims_ignored_for_other_reasons(self, build):
        d = build.run(*build.case_10007(prior_not_received_claims_90d=3))
        assert d.decision == D.EXECUTE

    def test_review_reasons_are_all_collected(self, build):
        events = (build.event(otp_verified=True),)
        evidence = build.paid(
            300000, shipment_events=events, prior_not_received_claims_90d=1
        )
        d = build.run(build.request(amount_paise=300000), evidence)
        assert set(d.reason_codes) == {
            R.OTP_VERIFIED_DELIVERY,
            R.PRIOR_CLAIMS,
            R.OVER_ACTION_LIMIT,
        }


class TestReasonNeedsReview:
    """Rule 13: a reason with no eligibility rule goes to a human (REASON_NEEDS_REVIEW)."""

    def test_other_reason_needs_review(self, build):
        d = build.run(build.request(reason=RequestReason.OTHER), build.evidence())
        assert (d.decision, d.reason_codes) == (
            D.NEEDS_APPROVAL,
            (R.REASON_NEEDS_REVIEW,),
        )

    @pytest.mark.parametrize("reason", [None, "FEELS_LIKE_IT"])
    def test_missing_or_unknown_reason_needs_review(self, build, reason):
        d = build.run(build.request(reason=reason), build.evidence())
        assert (d.decision, d.reason_codes) == (
            D.NEEDS_APPROVAL,
            (R.REASON_NEEDS_REVIEW,),
        )


# ---------- Combining stages ----------


class TestCombining:
    """DENY beats NEEDS_APPROVAL beats EXECUTE."""

    def _denied_and_over_limit(self, build) -> GatewayDecision:
        events = (build.event(at=NOW - timedelta(days=30)),)
        evidence = build.paid(300000, shipment_events=events)
        return build.run(build.request(amount_paise=300000), evidence)

    def test_deny_beats_needs_approval(self, build):
        d = self._denied_and_over_limit(build)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.CLAIM_WINDOW_EXPIRED,))

    def test_deny_result_hides_approval_reasons(self, build):
        d = self._denied_and_over_limit(build)
        assert R.OVER_ACTION_LIMIT not in d.reason_codes

    def test_clean_request_is_execute_with_ok(self, build):
        d = build.run(*build.case_10001())
        assert (d.decision, d.reason_codes) == (D.EXECUTE, (R.OK,))


# ---------- Other actions ----------


class TestReshipment:
    """Reshipments follow the same eligibility and limit rules."""

    def _request(self, build, **changes) -> ActionRequest:
        return build.request(action_type=ActionType.REQUEST_RESHIPMENT, **changes)

    def test_reshipment_within_limit_executes(self, build):
        d = build.run(self._request(build), build.evidence())
        assert d.decision == D.EXECUTE

    def test_reshipment_expired_window_denied(self, build):
        events = (build.event(at=NOW - timedelta(days=30)),)
        d = build.run(self._request(build), build.evidence(shipment_events=events))
        assert R.CLAIM_WINDOW_EXPIRED in d.reason_codes

    def test_reshipment_over_limit_needs_approval(self, build):
        d = build.run(self._request(build, amount_paise=250000), build.paid(250000))
        assert (d.decision, R.OVER_ACTION_LIMIT in d.reason_codes) == (
            D.NEEDS_APPROVAL,
            True,
        )


class TestCourierTicket:
    """Courier tickets only need ownership and idempotency."""

    def _request(self, build) -> ActionRequest:
        return build.request(
            action_type=ActionType.CREATE_COURIER_TICKET, amount_paise=None, reason=None
        )

    def test_courier_ticket_on_own_order_executes(self, build):
        d = build.run(self._request(build), build.evidence())
        assert (d.decision, d.reason_codes) == (D.EXECUTE, (R.OK,))

    def test_courier_ticket_other_customer_denied(self, build):
        evidence = build.evidence(order=build.order(customer_id=OTHER_CUSTOMER_ID))
        d = build.run(self._request(build), evidence)
        assert d.reason_codes == (R.ORDER_NOT_FOUND,)


class TestEscalation:
    """Escalation works without an order, but still checks ownership when given one (AGENT_ESCALATION)."""

    def _request(self, build, **changes) -> ActionRequest:
        return build.request(
            action_type=ActionType.ESCALATE_TO_HUMAN,
            amount_paise=None,
            reason=None,
            **changes,
        )

    def test_escalation_without_order_works(self, build):
        d = build.run(self._request(build, order_id=None), build.evidence(order=None))
        assert (d.decision, d.reason_codes) == (D.NEEDS_APPROVAL, (R.AGENT_ESCALATION,))

    def test_escalation_with_own_order_works(self, build):
        d = build.run(self._request(build), build.evidence())
        assert (d.decision, d.reason_codes) == (D.NEEDS_APPROVAL, (R.AGENT_ESCALATION,))

    def test_escalation_other_customer_order_denied(self, build):
        evidence = build.evidence(order=build.order(customer_id=OTHER_CUSTOMER_ID))
        d = build.run(self._request(build), evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.ORDER_NOT_FOUND,))

    def test_escalation_nonexistent_order_denied(self, build):
        d = build.run(self._request(build), build.evidence(order=None))
        assert (d.decision, d.reason_codes) == (D.DENY, (R.ORDER_NOT_FOUND,))

    def test_repeat_escalation_is_duplicate(self, build):
        request = self._request(build, order_id=None)
        evidence = build.evidence(
            order=None, existing_idempotency_keys=frozenset({request.idempotency_key()})
        )
        d = build.run(request, evidence)
        assert d.reason_codes == (R.DUPLICATE_ACTION,)


# ---------- Time, purity and identity ----------


class TestTimeAndPurity:
    """Naive datetimes fail loudly; the Gateway is pure; identity is never in the request."""

    def test_naive_now_raises(self, build):
        request, evidence = build.case_10001()
        with pytest.raises(ValueError):
            evaluate(request, evidence, build.cfg, datetime(2026, 11, 20, 12, 0))

    def test_naive_delivery_time_raises(self, build):
        naive = (NOW - timedelta(days=2)).replace(tzinfo=None)
        events = (build.event(at=naive),)
        with pytest.raises(ValueError):
            build.run(*build.case_10001(shipment_events=events))

    def test_same_inputs_same_decision(self, build):
        request, evidence = build.case_10001()
        assert build.run(request, evidence) == build.run(request, evidence)

    def test_outcome_depends_only_on_injected_now(self, build):
        request, evidence = build.case_10001()
        later = evaluate(request, evidence, build.cfg, NOW + timedelta(days=10))
        assert later.decision == D.DENY

    def test_request_has_no_customer_or_role_field(self):
        names = {f.name for f in fields(ActionRequest)}
        banned = {"customer_id", "role", "user", "user_id", "session", "session_id"}
        assert names.isdisjoint(banned)

    def test_session_customer_lives_in_evidence(self):
        assert "session_customer_id" in {f.name for f in fields(Evidence)}
