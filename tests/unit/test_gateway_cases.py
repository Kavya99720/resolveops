"""Unit tests for the gateway-only eval cases (real Gateway, no database, no model, no network)."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from scripts.eval_gateway import format_table, main
from services.agent.evals.gateway_cases import (
    DEFAULT_CASES_PATH,
    DEMO_NOW,
    GatewayCaseError,
    load_cases,
    parse_cases,
    run_cases,
)
from services.agent.gateway.models import (
    HARD_DENY_REASONS,
    REVIEW_ONLY_REASONS,
    Decision,
    ReasonCode,
)


def good_case(**changes: Any) -> dict[str, Any]:
    """A valid case dict (a clean not-received refund that executes)."""
    case: dict[str, Any] = {
        "id": "demo_case",
        "description": "A clean claim.",
        "proposal": {
            "action_type": "REQUEST_REFUND",
            "order_id": "DM-10001",
            "reason": "NOT_RECEIVED",
            "amount_paise": 149900,
        },
        "evidence": {
            "session_customer_id": 1,
            "order": {
                "id": "DM-10001",
                "customer_id": 1,
                "payment_method": "UPI",
                "total_paise": 149900,
                "status": "DELIVERED",
            },
            "items": [
                {"sku": "EAR-101", "qty": 1, "unit_price_paise": 149900, "shipment_status": "DELIVERED"}
            ],
            "payments": [
                {"id": 1, "amount_paise": 149900, "status": "CAPTURED", "at": "2026-11-11T12:00:00+00:00"}
            ],
            "shipment_events": [{"type": "DELIVERED", "at": "2026-11-18T12:00:00+00:00"}],
        },
        "expected": {"decision": "EXECUTE", "reason_codes": ["OK"]},
    }
    case.update(copy.deepcopy(changes))
    return case


def error_text(data: object) -> str:
    """Return the GatewayCaseError text for invalid data."""
    with pytest.raises(GatewayCaseError) as info:
        parse_cases(data)
    return str(info.value)


# ---------- the real cases ----------


def test_all_real_cases_pass_the_real_gateway() -> None:
    results = run_cases(load_cases())
    failed = [
        f"{r.case_id}: expected {r.expected_decision} {r.expected_reasons}, "
        f"got {r.actual_decision} {r.actual_reasons}"
        for r in results
        if not r.passed
    ]
    assert not failed, "\n".join(failed)


def test_real_case_ids_are_unique_and_there_are_many() -> None:
    cases = load_cases()
    assert len(cases) >= 40
    assert len({c.id for c in cases}) == len(cases)


def test_every_decision_is_covered() -> None:
    decisions = {c.expected_decision for c in load_cases()}
    assert decisions == {d.value for d in Decision}


def test_every_reason_code_is_covered_by_some_case() -> None:
    covered = {code for c in load_cases() for code in c.expected_reasons}
    assert covered == {r.value for r in ReasonCode}


def test_hard_deny_versus_review_only_split_holds_in_every_case() -> None:
    """DENY cases hold only hard-deny reasons, review cases only review-only ones."""
    hard = {r.value for r in HARD_DENY_REASONS}
    review = {r.value for r in REVIEW_ONLY_REASONS} - {ReasonCode.OK.value}
    for case in load_cases():
        if case.expected_decision == "DENY":
            assert case.expected_reasons <= hard, case.id
        elif case.expected_decision == "NEEDS_APPROVAL":
            assert case.expected_reasons <= review, case.id
        else:
            assert case.expected_reasons == {ReasonCode.OK.value}, case.id


def test_stage_order_cases_exist() -> None:
    ids = {c.id for c in load_cases()}
    assert {
        "deny_beats_review",
        "review_beats_execute",
        "ownership_beats_deny_rules",
        "invalid_request_beats_ownership",
        "repeat_beats_deny_rules",
    } <= ids


def test_double_charge_combination_cases_are_present() -> None:
    by_id = {c.id: c for c in load_cases()}
    over = by_id["double_charge_over_limit_review"]
    assert over.request.amount_paise == 249900
    assert (over.expected_decision, over.expected_reasons) == ("NEEDS_APPROVAL", {"OVER_ACTION_LIMIT"})
    triple = by_id["double_charge_triple_execute"]
    assert triple.request.amount_paise == 119800 and triple.expected_decision == "EXECUTE"
    assert by_id["double_charge_triple_all_three_deny"].expected_reasons == {"AMOUNT_EXCEEDS_DUPLICATE"}


def test_limit_boundaries_are_present() -> None:
    by_id = {c.id: c for c in load_cases()}
    assert by_id["limit_exactly_200000_execute"].request.amount_paise == 200000
    assert by_id["limit_200001_review"].request.amount_paise == 200001
    assert by_id["customer_limit_exactly_500000_execute"].evidence.auto_executed_refund_total_30d_paise == 300000
    assert by_id["customer_limit_500001_review"].evidence.auto_executed_refund_total_30d_paise == 300001


# ---------- the runner ----------


def test_runner_reports_a_wrong_expectation_as_failed() -> None:
    wrong = good_case(expected={"decision": "DENY", "reason_codes": ["CLAIM_WINDOW_EXPIRED"]})
    [result] = run_cases(parse_cases({"cases": [wrong]}))
    assert result.passed is False
    assert result.expected_decision == "DENY"
    assert result.actual_decision == "EXECUTE"
    assert result.actual_reasons == ("OK",)


def test_runner_fails_when_reason_codes_differ_even_if_decision_matches() -> None:
    wrong = good_case(expected={"decision": "EXECUTE", "reason_codes": ["OK", "GPS_MISMATCH"]})
    [result] = run_cases(parse_cases({"cases": [wrong]}))
    assert result.passed is False


def test_runner_passes_a_correct_case() -> None:
    [result] = run_cases(parse_cases({"cases": [good_case()]}))
    assert result.passed is True
    assert result.expected_reasons == result.actual_reasons == ("OK",)


def test_demo_clock_is_the_fixed_time() -> None:
    assert DEMO_NOW.isoformat() == "2026-11-20T12:00:00+00:00"


# ---------- the command line ----------


def test_cli_prints_summary_line_and_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    code = main()
    output = capsys.readouterr().out
    total = len(load_cases())
    assert code == 0
    assert f"gateway-only: {total}/{total} passed" in output
    assert "dnr_clean_execute" in output


def test_table_shows_reasons_only_for_failures() -> None:
    wrong = good_case(expected={"decision": "DENY", "reason_codes": ["CLAIM_WINDOW_EXPIRED"]})
    table = format_table(run_cases(parse_cases({"cases": [wrong, good_case(id="other_case")]})))
    assert table.count("FAIL") == 1
    assert "expected reasons: CLAIM_WINDOW_EXPIRED" in table
    assert "actual reasons:   OK" in table


# ---------- the loader rejects bad files ----------


def test_valid_case_loads() -> None:
    [case] = parse_cases({"cases": [good_case()]})
    assert case.request.amount_paise == 149900
    assert case.expected_reasons == frozenset({"OK"})


def test_unknown_action_is_rejected() -> None:
    proposal = good_case()["proposal"] | {"action_type": "SEND_GIFT"}
    assert "unknown value 'SEND_GIFT'" in error_text({"cases": [good_case(proposal=proposal)]})


def test_unknown_decision_is_rejected() -> None:
    expected = {"decision": "MAYBE", "reason_codes": ["OK"]}
    assert "unknown value 'MAYBE'" in error_text({"cases": [good_case(expected=expected)]})


def test_unknown_reason_code_is_rejected() -> None:
    expected = {"decision": "EXECUTE", "reason_codes": ["NOPE"]}
    assert "unknown value 'NOPE'" in error_text({"cases": [good_case(expected=expected)]})


def test_duplicate_id_is_rejected() -> None:
    assert "duplicate id" in error_text({"cases": [good_case(), good_case()]})


def test_email_is_rejected() -> None:
    text = error_text({"cases": [good_case(description="write to someone@gmail.com")]})
    assert "email" in text


@pytest.mark.parametrize(
    "text",
    ["key sk-abcdefghijklmnopqrstuvwx", "gsk_abcdefghijklmnopqrstuvwx", "password: hunter2hunter2", "b" * 45],
)
def test_key_like_text_is_rejected(text: str) -> None:
    assert "secret" in error_text({"cases": [good_case(description=text)]})


def test_naive_time_is_rejected() -> None:
    evidence = good_case()["evidence"]
    evidence["shipment_events"] = [{"type": "DELIVERED", "at": "2026-11-18T12:00:00"}]
    assert "needs a timezone" in error_text({"cases": [good_case(evidence=evidence)]})


def test_unknown_event_type_status_and_method_are_rejected() -> None:
    evidence = good_case()["evidence"]
    evidence["shipment_events"] = [{"type": "TELEPORTED", "at": "2026-11-18T12:00:00+00:00"}]
    evidence["payments"][0]["status"] = "PAID"
    evidence["order"]["payment_method"] = "CHEQUE"
    text = error_text({"cases": [good_case(evidence=evidence)]})
    assert "TELEPORTED" in text and "PAID" in text and "CHEQUE" in text


def test_unknown_and_missing_keys_are_rejected() -> None:
    raw = good_case(extra_field=1)
    del raw["expected"]
    text = error_text({"cases": [raw]})
    assert "unknown keys" in text and "missing keys" in text


def test_float_amount_is_rejected() -> None:
    proposal = good_case()["proposal"] | {"amount_paise": 1499.5}
    assert "amount_paise must be a whole number" in error_text({"cases": [good_case(proposal=proposal)]})


def test_empty_reason_codes_are_rejected() -> None:
    expected = {"decision": "EXECUTE", "reason_codes": []}
    assert "non-empty list" in error_text({"cases": [good_case(expected=expected)]})


def test_bad_top_level_is_rejected() -> None:
    assert "top level" in error_text([])
    assert "non-empty list" in error_text({"cases": []})


def test_bases_key_is_allowed_and_ignored() -> None:
    assert parse_cases({"bases": {"x": 1}, "cases": [good_case()]})


def test_real_file_path_exists() -> None:
    assert DEFAULT_CASES_PATH.is_file()
