"""Unit tests for the Action Gateway (pure code, no database, no network)."""

from __future__ import annotations

import hashlib
from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone

import pytest

from services.agent.gateway.gateway import evaluate
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    ActiveRemedy,
    Decision as D,
    Evidence,
    EventType,
    GatewayDecision,
    HARD_DENY_REASONS,
    REVIEW_ONLY_REASONS,
    ReasonCode as R,
    RefundStatus,
    RequestReason,
    is_waivable,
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
            {"refund_id": 5},
        ],
    )
    def test_key_changes_with_each_part(self, build, change):
        assert build.request(**change).idempotency_key() != (
            build.request().idempotency_key()
        )

    def test_retries_of_different_refunds_have_different_keys(self, build):
        request, _ = build.retry_case()  # refund 5
        assert replace(request, refund_id=6).idempotency_key() != request.idempotency_key()
        assert replace(request, refund_id=5).idempotency_key() == request.idempotency_key()

    def test_key_is_a_hash_of_the_parts_with_an_empty_refund_id(self, build):
        request = build.request()
        assert request.refund_id is None
        raw = "DM-10001|REQUEST_REFUND|NOT_RECEIVED|149900|"  # empty value at the end
        assert request.idempotency_key() == hashlib.sha256(raw.encode("utf-8")).hexdigest()
        with_refund = replace(request, refund_id=5)
        assert with_refund.idempotency_key() == hashlib.sha256((raw + "5").encode()).hexdigest()

    def test_repeat_of_a_retry_is_a_duplicate_but_another_refund_is_not(self, build):
        request, evidence = build.retry_case()
        evidence = replace(evidence, existing_idempotency_keys=frozenset({request.idempotency_key()}))
        assert build.run(request, evidence).reason_codes == (R.DUPLICATE_ACTION,)
        other = replace(request, refund_id=6)  # a different refund is not blocked by that key
        assert R.DUPLICATE_ACTION not in build.run(other, evidence).reason_codes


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


class TestReturnedToOrigin:
    """Rule 7c: a prepaid order the courier brought back (NOT_RETURNED_TO_ORIGIN)."""

    def test_prepaid_rto_refund_within_limit_executes(self, build):
        d = build.run(*build.rto_case())
        assert (d.decision, d.reason_codes) == (D.EXECUTE, (R.OK,))

    def test_prepaid_rto_over_action_limit_needs_approval(self, build):
        request, evidence = build.rto_case(
            order=build.order(id="DM-90002", status="RTO", total_paise=300000),
            payments=(build.payment(amount_paise=300000),),
        )
        d = build.run(replace(request, amount_paise=300000), evidence)
        assert (d.decision, d.reason_codes) == (D.NEEDS_APPROVAL, (R.OVER_ACTION_LIMIT,))

    def test_non_rto_order_denied(self, build):
        request, evidence = build.rto_case(
            order=build.order(id="DM-90002", status="DELIVERED")
        )
        d = build.run(request, evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.NOT_RETURNED_TO_ORIGIN,))

    def test_cod_rto_still_denied_as_unpaid(self, build):
        request, evidence = build.rto_case(
            order=build.order(id="DM-90002", status="RTO", payment_method="COD"),
            payments=(),
        )
        d = build.run(request, evidence)
        assert d.decision == D.DENY
        assert R.COD_NOT_PAID in d.reason_codes

    def test_rto_with_nothing_captured_denied(self, build):
        request, evidence = build.rto_case(
            payments=(build.payment(status="AUTHORIZED"),),
        )
        d = build.run(request, evidence)
        assert (d.decision, R.REFUND_EXCEEDS_CAPTURED in d.reason_codes) == (D.DENY, True)

    def test_rto_refund_over_captured_denied(self, build):
        request, evidence = build.rto_case()
        d = build.run(replace(request, amount_paise=149901), evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.REFUND_EXCEEDS_CAPTURED,))

    def test_rto_other_customers_order_not_found(self, build):
        request, evidence = build.rto_case(
            order=build.order(id="DM-90002", status="RTO", customer_id=OTHER_CUSTOMER_ID)
        )
        d = build.run(request, evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.ORDER_NOT_FOUND,))

    def test_rto_rule_ignored_for_other_reasons(self, build):
        d = build.run(*build.case_10001())  # NOT_RECEIVED on a delivered order
        assert R.NOT_RETURNED_TO_ORIGIN not in d.reason_codes

    def test_rto_reshipment_always_goes_to_a_human(self, build):
        # The RTO rule is refund-only, so a reshipment with this reason is reviewed.
        request, evidence = build.rto_case()
        d = build.run(replace(request, action_type=ActionType.REQUEST_RESHIPMENT), evidence)
        assert (d.decision, d.reason_codes) == (D.NEEDS_APPROVAL, (R.REASON_NEEDS_REVIEW,))

    def test_rto_reshipment_for_cod_order_is_never_executed(self, build):
        request, evidence = build.rto_case(
            order=build.order(id="DM-90002", status="RTO", payment_method="COD"),
            payments=(),
        )
        d = build.run(replace(request, action_type=ActionType.REQUEST_RESHIPMENT), evidence)
        assert d.decision != D.EXECUTE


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


class TestGpsMismatch:
    """Rule 9b: a DELIVERED event far from the address needs a human (GPS_MISMATCH)."""

    def test_above_threshold_needs_approval(self, build):
        events = (build.event(gps_mismatch_m=501),)
        d = build.run(*build.case_10001(shipment_events=events))
        assert (d.decision, d.reason_codes) == (D.NEEDS_APPROVAL, (R.GPS_MISMATCH,))

    @pytest.mark.parametrize("gps", [None, 0, 499, 500])
    def test_at_or_below_threshold_passes(self, build, gps):
        events = (build.event(gps_mismatch_m=gps),)
        d = build.run(*build.case_10001(shipment_events=events))
        assert (d.decision, d.reason_codes) == (D.EXECUTE, (R.OK,))

    @pytest.mark.parametrize("gps", [501, 1000, 10**6])
    def test_far_mismatch_never_executes(self, build, gps):
        events = (build.event(gps_mismatch_m=gps),)
        d = build.run(*build.case_10001(shipment_events=events))
        assert d.decision != D.EXECUTE

    def test_threshold_comes_from_the_config(self, build):
        request, evidence = build.case_10001(shipment_events=(build.event(gps_mismatch_m=150),))
        strict = replace(build.cfg, gps_mismatch_review_m=100)
        assert evaluate(request, evidence, strict, NOW).reason_codes == (R.GPS_MISMATCH,)
        assert evaluate(request, evidence, build.cfg, NOW).decision == D.EXECUTE

    def test_applies_to_reshipments_too(self, build):
        request, evidence = build.case_10001(shipment_events=(build.event(gps_mismatch_m=900),))
        d = build.run(replace(request, action_type=ActionType.REQUEST_RESHIPMENT), evidence)
        assert (d.decision, d.reason_codes) == (D.NEEDS_APPROVAL, (R.GPS_MISMATCH,))

    def test_uses_the_latest_delivered_event(self, build):
        events = (
            build.event(at=NOW - timedelta(days=5), gps_mismatch_m=900),
            build.event(at=NOW - timedelta(days=2), gps_mismatch_m=10),
        )
        d = build.run(*build.case_10001(shipment_events=events))
        assert d.decision == D.EXECUTE

    def test_ignored_for_other_reasons(self, build):
        events = (build.event(gps_mismatch_m=900),)
        d = build.run(*build.case_10007(shipment_events=events))
        assert d.decision == D.EXECUTE

    def test_deny_still_beats_gps(self, build):
        events = (build.event(at=NOW - timedelta(days=30), gps_mismatch_m=900),)
        d = build.run(*build.case_10001(shipment_events=events))
        assert (d.decision, d.reason_codes) == (D.DENY, (R.CLAIM_WINDOW_EXPIRED,))

    def test_collected_with_other_review_reasons(self, build):
        events = (build.event(otp_verified=True, gps_mismatch_m=900),)
        d = build.run(*build.case_10001(shipment_events=events))
        assert set(d.reason_codes) == {R.OTP_VERIFIED_DELIVERY, R.GPS_MISMATCH}


class TestWaivableReasons:
    """Hard-deny reasons can never be waived by a person; review-only reasons can."""

    def test_deny_decisions_are_never_waivable(self, build):
        request, evidence = build.case_10009()  # COD, nothing paid
        d = build.run(request, evidence)
        assert d.decision == D.DENY and not is_waivable(d.reason_codes)

    def test_needs_approval_decisions_are_waivable(self, build):
        d = build.run(*build.case_10002())  # over the action limit
        assert d.decision == D.NEEDS_APPROVAL and is_waivable(d.reason_codes)

    def test_one_hard_reason_makes_the_whole_set_unwaivable(self):
        assert not is_waivable([R.OVER_ACTION_LIMIT, R.REFUND_EXCEEDS_CAPTURED])
        assert is_waivable([R.OVER_ACTION_LIMIT, R.GPS_MISMATCH])
        assert is_waivable([])

    def test_ownership_duplicate_window_and_cap_are_hard(self):
        for reason in (
            R.ORDER_NOT_FOUND,
            R.DUPLICATE_ACTION,
            R.CLAIM_WINDOW_EXPIRED,
            R.REFUND_EXCEEDS_CAPTURED,
            R.COD_NOT_PAID,
        ):
            assert reason in HARD_DENY_REASONS

    def test_otp_prior_claims_limits_gps_escalation_are_review_only(self):
        for reason in (
            R.OTP_VERIFIED_DELIVERY,
            R.PRIOR_CLAIMS,
            R.OVER_ACTION_LIMIT,
            R.OVER_CUSTOMER_LIMIT_30D,
            R.GPS_MISMATCH,
            R.AGENT_ESCALATION,
        ):
            assert reason in REVIEW_ONLY_REASONS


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


# ---------- One remedy per order and reason (M5-4b) ----------

REFUND = ActionType.REQUEST_REFUND
RESHIP = ActionType.REQUEST_RESHIPMENT


class TestRemedyAlreadyExists:
    """An active refund/reshipment with the same reason blocks another one."""

    def _remedy(self, action: ActionType, reason: RequestReason = RequestReason.NOT_RECEIVED):
        return ActiveRemedy(action, reason)

    @pytest.mark.parametrize("earlier, now_asking", [(REFUND, RESHIP), (RESHIP, REFUND)])
    def test_second_remedy_same_reason_denied(self, build, earlier, now_asking):
        evidence = build.evidence(active_remedies=(self._remedy(earlier),))
        d = build.run(build.request(action_type=now_asking), evidence)
        assert (d.decision, d.reason_codes) == (D.DENY, (R.REMEDY_ALREADY_EXISTS,))

    def test_different_reason_is_not_blocked(self, build):
        remedy = self._remedy(REFUND, RequestReason.OTHER)
        d = build.run(build.request(action_type=RESHIP), build.evidence(active_remedies=(remedy,)))
        assert R.REMEDY_ALREADY_EXISTS not in d.reason_codes
        assert d.decision == D.EXECUTE

    def test_no_active_remedy_is_not_blocked(self, build):
        d = build.run(build.request(), build.evidence())
        assert (d.decision, d.reason_codes) == (D.EXECUTE, (R.OK,))

    def test_exact_repeat_still_reports_duplicate_action(self, build):
        request = build.request(action_type=RESHIP)
        evidence = build.evidence(
            active_remedies=(self._remedy(RESHIP),),
            existing_idempotency_keys=frozenset({request.idempotency_key()}),
        )
        assert build.run(request, evidence).reason_codes == (R.DUPLICATE_ACTION,)

    def test_retry_ticket_and_escalation_are_unaffected(self, build):
        evidence = build.evidence(active_remedies=(self._remedy(REFUND),))
        ticket = build.request(
            action_type=ActionType.CREATE_COURIER_TICKET, amount_paise=None, reason=None
        )
        escalation = build.request(
            action_type=ActionType.ESCALATE_TO_HUMAN, amount_paise=None, reason=None
        )
        retry = build.request(
            action_type=ActionType.RETRY_FAILED_REFUND, reason=None, refund_id=7
        )
        assert build.run(ticket, evidence).decision == D.EXECUTE
        assert build.run(escalation, evidence).reason_codes == (R.AGENT_ESCALATION,)
        assert R.REMEDY_ALREADY_EXISTS not in build.run(retry, evidence).reason_codes


class TestReshipmentDuplicateCharge:
    """A reshipment for a double charge is denied by the Gateway alone."""

    def test_denied_as_invalid_request(self, build):
        request = build.request(action_type=RESHIP, reason=RequestReason.DUPLICATE_CHARGE)
        d = build.run(request, build.evidence())
        assert d.decision == D.DENY
        assert R.INVALID_REQUEST in d.reason_codes

    def test_refund_for_duplicate_charge_is_not_hit_by_this_rule(self, build):
        request = build.request(reason=RequestReason.DUPLICATE_CHARGE)
        d = build.run(request, build.evidence())
        assert R.INVALID_REQUEST not in d.reason_codes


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
