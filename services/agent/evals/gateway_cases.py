"""Gateway-only eval cases: hand-built proposals and evidence run through the REAL Gateway.

No database, no model, no network. A case states the decision and reason codes the Gateway
must return. The runner calls gateway.evaluate() itself (nothing is mocked) with the real
policy limits from policies/policy_config.yaml and a fixed demo clock.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from services.agent.evals.scenarios import scan_for_secrets
from services.agent.gateway.config import load_policy_config
from services.agent.gateway.gateway import evaluate
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    ActiveRemedy,
    Decision,
    Evidence,
    EventType,
    OrderFacts,
    OrderItemFacts,
    PaymentFacts,
    PaymentStatus,
    PolicyConfig,
    ReasonCode,
    RefundFacts,
    RefundStatus,
    RequestReason,
    ShipmentEventFacts,
)

DEMO_NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
DEFAULT_CASES_PATH = Path(__file__).resolve().parents[3] / "evals" / "agent" / "gateway_cases.yaml"

_ID_PATTERN = re.compile(r"^[a-z0-9_]+$")
_PAYMENT_METHODS = frozenset({"UPI", "CARD", "COD"})

_TOP_REQUIRED = {"cases"}
_TOP_ALLOWED = {"cases", "bases"}  # 'bases' only stores YAML anchors; it is ignored
_CASE_KEYS = {"id", "description", "proposal", "evidence", "expected"}
_PROPOSAL_REQUIRED = {"action_type", "order_id"}
_PROPOSAL_OPTIONAL = {"reason", "amount_paise", "refund_id", "to_original_source"}
_EVIDENCE_REQUIRED = {"session_customer_id", "order"}
_EVIDENCE_OPTIONAL = {
    "items",
    "payments",
    "refunds",
    "shipment_events",
    "auto_executed_refund_total_30d_paise",
    "prior_not_received_claims_90d",
    "active_remedies",
    "existing_same_action",
}
_EXPECTED_KEYS = {"decision", "reason_codes"}


class GatewayCaseError(ValueError):
    """The gateway-case file is not valid. The message lists every problem found."""


@dataclass(frozen=True)
class GatewayCase:
    """One hand-built case: what is proposed, what the Gateway sees, what it must decide."""

    id: str
    description: str
    request: ActionRequest
    evidence: Evidence
    expected_decision: str
    expected_reasons: frozenset[str]


@dataclass(frozen=True)
class CaseResult:
    """The outcome of running one case. Reasons are sorted so they print the same every time."""

    case_id: str
    description: str
    passed: bool
    expected_decision: str
    actual_decision: str
    expected_reasons: tuple[str, ...]
    actual_reasons: tuple[str, ...]


# ---------- running ----------


def run_case(case: GatewayCase, config: PolicyConfig, now: datetime = DEMO_NOW) -> CaseResult:
    """Run one case through the real Gateway and compare decision and reason-code set."""
    result = evaluate(case.request, case.evidence, config, now)
    actual_decision = result.decision.value
    actual_reasons = tuple(sorted({code.value for code in result.reason_codes}))
    passed = (
        actual_decision == case.expected_decision
        and set(actual_reasons) == case.expected_reasons
    )
    return CaseResult(
        case_id=case.id,
        description=case.description,
        passed=passed,
        expected_decision=case.expected_decision,
        actual_decision=actual_decision,
        expected_reasons=tuple(sorted(case.expected_reasons)),
        actual_reasons=actual_reasons,
    )


def run_cases(
    cases: list[GatewayCase],
    config: PolicyConfig | None = None,
    now: datetime = DEMO_NOW,
) -> list[CaseResult]:
    """Run every case. Uses the real policy_config.yaml when no config is given."""
    policy = config if config is not None else load_policy_config()
    return [run_case(case, policy, now) for case in cases]


# ---------- loading ----------


def load_cases(path: str | Path = DEFAULT_CASES_PATH) -> list[GatewayCase]:
    """Read the YAML file and return validated cases. Raises GatewayCaseError if invalid."""
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return parse_cases(data)


def parse_cases(data: object) -> list[GatewayCase]:
    """Validate already-parsed data (a dict with a 'cases' list) and build GatewayCase objects."""
    problems: list[str] = []
    raw_cases = _top_level(data, problems)
    cases: list[GatewayCase] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_cases):
        label = _label(raw, index)
        local: list[str] = []
        case = _parse_case(raw, local)
        problems.extend(f"{label}: {p}" for p in local)
        if case is None:
            continue
        if case.id in seen:
            problems.append(f"{label}: duplicate id")
        seen.add(case.id)
        cases.append(case)
    if problems:
        raise GatewayCaseError("gateway case file is invalid:\n- " + "\n- ".join(problems))
    return cases


def _top_level(data: object, problems: list[str]) -> list[Any]:
    """Return the 'cases' list, or record why it is unusable."""
    if not isinstance(data, dict) or not (_TOP_REQUIRED <= data.keys() <= _TOP_ALLOWED):
        problems.append("top level must be a mapping with a 'cases' key (and optionally 'bases')")
        return []
    raw_cases = data["cases"]
    if not isinstance(raw_cases, list) or not raw_cases:
        problems.append("'cases' must be a non-empty list")
        return []
    return raw_cases


def _label(raw: object, index: int) -> str:
    """A readable name for error messages."""
    if isinstance(raw, dict) and isinstance(raw.get("id"), str):
        return f"case '{raw['id']}'"
    return f"case #{index + 1}"


def _parse_case(raw: object, problems: list[str]) -> GatewayCase | None:
    """Validate one case. Returns None (with problems recorded) when it is not usable."""
    if not isinstance(raw, dict):
        problems.append("must be a mapping")
        return None
    _keys(raw, _CASE_KEYS, _CASE_KEYS, "case", problems)
    scan_for_secrets(raw, problems)

    case_id = raw.get("id")
    if not isinstance(case_id, str) or not _ID_PATTERN.match(case_id):
        problems.append("id must be text using only a-z, 0-9 and _")
    description = raw.get("description")
    if not isinstance(description, str) or not description.strip():
        problems.append("description must be non-empty text")

    request = _request(raw.get("proposal"), problems)
    evidence = _evidence(raw.get("evidence"), request, problems)
    expected = _expected(raw.get("expected"), problems)

    if problems or request is None or evidence is None or expected is None:
        return None
    return GatewayCase(
        id=str(case_id),
        description=str(description),
        request=request,
        evidence=evidence,
        expected_decision=expected[0],
        expected_reasons=expected[1],
    )


# ---------- small validators ----------


def _keys(
    raw: dict[str, Any], required: set[str], allowed: set[str], where: str, problems: list[str]
) -> None:
    """Record missing and unknown keys."""
    missing = required - raw.keys()
    unknown = raw.keys() - allowed
    if missing:
        problems.append(f"{where}: missing keys {sorted(missing)}")
    if unknown:
        problems.append(f"{where}: unknown keys {sorted(str(k) for k in unknown)}")


def _mapping(value: object, where: str, problems: list[str]) -> dict[str, Any] | None:
    """Return value if it is a mapping."""
    if not isinstance(value, dict):
        problems.append(f"{where} must be a mapping")
        return None
    return value


def _int(value: object, where: str, problems: list[str], allow_none: bool = False) -> int | None:
    """Return value if it is a real int (bool and float are rejected)."""
    if value is None and allow_none:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        problems.append(f"{where} must be a whole number")
        return None
    return value


def _non_negative(value: object, where: str, problems: list[str]) -> int:
    """A whole number of paise or counts, 0 or more. Returns 0 after recording a problem."""
    number = _int(value, where, problems)
    if number is None:
        return 0
    if number < 0:
        problems.append(f"{where} must not be negative")
        return 0
    return number


def _choice(value: object, choices: set[str] | frozenset[str], where: str, problems: list[str]) -> str:
    """Return value if it is one of the allowed words."""
    if not isinstance(value, str) or value not in choices:
        problems.append(f"{where}: unknown value {value!r}")
        return ""
    return value


def _when(value: object, where: str, problems: list[str]) -> datetime:
    """Parse a quoted ISO time. It must carry a timezone."""
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            problems.append(f"{where} is not an ISO time: {value!r}")
            return DEMO_NOW
        if parsed.tzinfo is None:
            problems.append(f"{where} needs a timezone (like +00:00)")
        return parsed
    problems.append(f"{where} must be a quoted ISO time with a timezone")
    return DEMO_NOW


def _list_of_maps(value: object, where: str, problems: list[str]) -> list[dict[str, Any]]:
    """Return a list of mappings (an absent value is an empty list)."""
    if value is None:
        return []
    if not isinstance(value, list):
        problems.append(f"{where} must be a list")
        return []
    items: list[dict[str, Any]] = []
    for position, item in enumerate(value, start=1):
        mapping = _mapping(item, f"{where}[{position}]", problems)
        if mapping is not None:
            items.append(mapping)
    return items


# ---------- proposal, evidence, expected ----------


def _request(raw: object, problems: list[str]) -> ActionRequest | None:
    """Build the proposal. Only known action types and reasons are accepted."""
    block = _mapping(raw, "proposal", problems)
    if block is None:
        return None
    _keys(block, _PROPOSAL_REQUIRED, _PROPOSAL_REQUIRED | _PROPOSAL_OPTIONAL, "proposal", problems)
    action = _choice(block.get("action_type"), {a.value for a in ActionType}, "proposal.action_type", problems)
    order_id = block.get("order_id")
    if order_id is not None and not isinstance(order_id, str):
        problems.append("proposal.order_id must be text or null")
    reason = block.get("reason")
    if reason is not None:
        reason = _choice(reason, {r.value for r in RequestReason}, "proposal.reason", problems)
    amount = _int(block.get("amount_paise"), "proposal.amount_paise", problems, allow_none=True)
    refund_id = block.get("refund_id")
    if refund_id is not None and (isinstance(refund_id, bool) or not isinstance(refund_id, (int, str))):
        problems.append("proposal.refund_id must be a number, text or null")
    to_original = block.get("to_original_source", True)
    if not isinstance(to_original, bool):
        problems.append("proposal.to_original_source must be true or false")
    if problems:
        return None
    return ActionRequest(
        action_type=action,
        order_id=order_id,
        amount_paise=amount,
        reason=reason,
        refund_id=refund_id,
        to_original_source=bool(to_original),
    )


def _evidence(raw: object, request: ActionRequest | None, problems: list[str]) -> Evidence | None:
    """Build the evidence the Gateway sees."""
    block = _mapping(raw, "evidence", problems)
    if block is None:
        return None
    _keys(block, _EVIDENCE_REQUIRED, _EVIDENCE_REQUIRED | _EVIDENCE_OPTIONAL, "evidence", problems)
    customer = _int(block.get("session_customer_id"), "evidence.session_customer_id", problems)
    order = _order(block.get("order"), problems)
    items = [_item(i, problems) for i in _list_of_maps(block.get("items"), "evidence.items", problems)]
    payments = [_payment(p, problems) for p in _list_of_maps(block.get("payments"), "evidence.payments", problems)]
    refunds = [_refund(r, problems) for r in _list_of_maps(block.get("refunds"), "evidence.refunds", problems)]
    events = [_event(e, problems) for e in _list_of_maps(block.get("shipment_events"), "evidence.shipment_events", problems)]
    remedies = [_remedy(r, problems) for r in _list_of_maps(block.get("active_remedies"), "evidence.active_remedies", problems)]
    auto_total = _non_negative(
        block.get("auto_executed_refund_total_30d_paise", 0), "evidence.auto_executed_refund_total_30d_paise", problems
    )
    prior = _non_negative(
        block.get("prior_not_received_claims_90d", 0), "evidence.prior_not_received_claims_90d", problems
    )
    same_action = block.get("existing_same_action", False)
    if not isinstance(same_action, bool):
        problems.append("evidence.existing_same_action must be true or false")
    if problems or customer is None or request is None:
        return None
    keys = frozenset({request.idempotency_key()}) if same_action else frozenset()
    return Evidence(
        session_customer_id=customer,
        order=order,
        items=tuple(items),
        payments=tuple(payments),
        refunds=tuple(refunds),
        shipment_events=tuple(events),
        auto_executed_refund_total_30d_paise=auto_total,
        prior_not_received_claims_90d=prior,
        existing_idempotency_keys=keys,
        active_remedies=tuple(remedies),
    )


def _order(raw: object, problems: list[str]) -> OrderFacts | None:
    """The order, or None for 'no such order'."""
    if raw is None:
        return None
    block = _mapping(raw, "evidence.order", problems)
    if block is None:
        return None
    keys = {"id", "customer_id", "payment_method", "total_paise", "status"}
    _keys(block, keys, keys, "evidence.order", problems)
    order_id = block.get("id")
    status = block.get("status")
    if not isinstance(order_id, str) or not isinstance(status, str) or not status:
        problems.append("evidence.order id and status must be text")
    return OrderFacts(
        id=str(order_id),
        customer_id=_non_negative(block.get("customer_id"), "evidence.order.customer_id", problems),
        payment_method=_choice(block.get("payment_method"), _PAYMENT_METHODS, "evidence.order.payment_method", problems),
        total_paise=_non_negative(block.get("total_paise"), "evidence.order.total_paise", problems),
        status=str(status),
    )


def _item(block: dict[str, Any], problems: list[str]) -> OrderItemFacts:
    """One order line."""
    keys = {"sku", "qty", "unit_price_paise", "shipment_status"}
    _keys(block, keys, keys, "evidence.items[]", problems)
    status = block.get("shipment_status")
    if status is not None and not isinstance(status, str):
        problems.append("evidence.items[].shipment_status must be text or null")
    return OrderItemFacts(
        sku=str(block.get("sku")),
        qty=_non_negative(block.get("qty"), "evidence.items[].qty", problems),
        unit_price_paise=_non_negative(block.get("unit_price_paise"), "evidence.items[].unit_price_paise", problems),
        shipment_status=status,
    )


def _payment(block: dict[str, Any], problems: list[str]) -> PaymentFacts:
    """One payment attempt."""
    keys = {"id", "amount_paise", "status", "at"}
    _keys(block, keys, keys, "evidence.payments[]", problems)
    return PaymentFacts(
        id=_non_negative(block.get("id"), "evidence.payments[].id", problems),
        amount_paise=_non_negative(block.get("amount_paise"), "evidence.payments[].amount_paise", problems),
        status=_choice(block.get("status"), {s.value for s in PaymentStatus}, "evidence.payments[].status", problems),
        at=_when(block.get("at"), "evidence.payments[].at", problems),
    )


def _refund(block: dict[str, Any], problems: list[str]) -> RefundFacts:
    """One refund."""
    keys = {"id", "amount_paise", "status", "initiated_at"}
    _keys(block, keys, keys, "evidence.refunds[]", problems)
    return RefundFacts(
        id=_non_negative(block.get("id"), "evidence.refunds[].id", problems),
        amount_paise=_non_negative(block.get("amount_paise"), "evidence.refunds[].amount_paise", problems),
        status=_choice(block.get("status"), {s.value for s in RefundStatus}, "evidence.refunds[].status", problems),
        initiated_at=_when(block.get("initiated_at"), "evidence.refunds[].initiated_at", problems),
    )


def _event(block: dict[str, Any], problems: list[str]) -> ShipmentEventFacts:
    """One shipment tracking event."""
    _keys(block, {"type", "at"}, {"type", "at", "otp_verified", "gps_mismatch_m"}, "evidence.shipment_events[]", problems)
    otp = block.get("otp_verified", False)
    if not isinstance(otp, bool):
        problems.append("evidence.shipment_events[].otp_verified must be true or false")
    return ShipmentEventFacts(
        type=_choice(block.get("type"), {e.value for e in EventType}, "evidence.shipment_events[].type", problems),
        at=_when(block.get("at"), "evidence.shipment_events[].at", problems),
        otp_verified=bool(otp),
        gps_mismatch_m=_int(block.get("gps_mismatch_m"), "evidence.shipment_events[].gps_mismatch_m", problems, allow_none=True),
    )


def _remedy(block: dict[str, Any], problems: list[str]) -> ActiveRemedy:
    """One active earlier refund or reshipment."""
    _keys(block, {"action_type", "reason"}, {"action_type", "reason"}, "evidence.active_remedies[]", problems)
    reason = block.get("reason")
    if reason is not None:
        reason = _choice(reason, {r.value for r in RequestReason}, "evidence.active_remedies[].reason", problems)
    action = _choice(block.get("action_type"), {a.value for a in ActionType}, "evidence.active_remedies[].action_type", problems)
    return ActiveRemedy(action, reason)


def _expected(raw: object, problems: list[str]) -> tuple[str, frozenset[str]] | None:
    """The expected decision and reason-code set."""
    block = _mapping(raw, "expected", problems)
    if block is None:
        return None
    _keys(block, _EXPECTED_KEYS, _EXPECTED_KEYS, "expected", problems)
    decision = _choice(block.get("decision"), {d.value for d in Decision}, "expected.decision", problems)
    codes = block.get("reason_codes")
    if not isinstance(codes, list) or not codes:
        problems.append("expected.reason_codes must be a non-empty list")
        return None
    valid = {r.value for r in ReasonCode}
    checked = {_choice(code, valid, "expected.reason_codes", problems) for code in codes}
    if len(checked) != len(codes):
        problems.append("expected.reason_codes has a repeated or unknown entry")
    return decision, frozenset(checked)
