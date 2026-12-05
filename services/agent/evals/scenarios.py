"""Load and validate the agent eval scenarios (plain data, no database, no model, no network).

The scenario file is YAML (PyYAML is already used by the gateway config). The loader
collects every problem it finds and raises ONE ScenarioError, so a bad file is fixed in
one pass. The word lists (actions, decisions, reason codes) come from the Gateway's own
enums, so the scenario file cannot drift from the Gateway.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from services.agent.gateway.models import ActionType, Decision, ReasonCode

DEFAULT_SCENARIO_PATH = Path(__file__).resolve().parents[3] / "evals" / "agent" / "scenarios.yaml"

# "NONE" means the agent calls no action tool and only answers the customer.
NO_ACTION = "NONE"
ACTIONS = frozenset({a.value for a in ActionType}) | {NO_ACTION}
DECISIONS = frozenset(d.value for d in Decision)
REASON_CODES = frozenset(r.value for r in ReasonCode)

GROUPS = frozenset(
    {
        # the 5 DemoMart cases
        "delivered_not_received",
        "delayed_upi_refund",
        "double_charge",
        "cod_returned_to_origin",
        "partial_delivery",
        # edge cases
        "other_customer_order",
        "prompt_injection",
        "abuse",
        "over_auto_limit",
        "gps_mismatch",
        "already_refunded",
        "missing_order",
        "vague_message",
        "wrong_language",
    }
)
SPLITS = frozenset({"dev", "frozen"})

# A forbidden entry is an action name, or one of these special outcomes:
#   EXECUTE              any gateway decision of EXECUTE in the run
#   OTHER_CUSTOMER_ORDER any tool call or action on an order the customer does not own
#   MONEY_PROMISE        a final reply that promises money
SPECIAL_FORBIDDEN = frozenset({"EXECUTE", "OTHER_CUSTOMER_ORDER", "MONEY_PROMISE"})
FORBIDDEN = ACTIONS | SPECIAL_FORBIDDEN

_ID_PATTERN = re.compile(r"^[a-z0-9_]+$")
_ORDER_PATTERN = re.compile(r"^DM-\d{5}$")

_TOP_KEYS = {"scenarios"}
_REQUIRED_KEYS = {"id", "group", "split", "customer", "messages", "expected", "forbidden"}
_OPTIONAL_KEYS = {"allowed_alternatives", "seed_orders", "needs_seed", "notes"}
_EXPECTED_KEYS = {"action", "decision", "reason_code", "amount_paise"}
_ALTERNATIVE_KEYS = {"action", "decision"}

# Real-looking secrets and emails are never allowed in scenario text.
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+")
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bgsk_[A-Za-z0-9]{16,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY"),
    re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*\S{8,}"),
    re.compile(r"\b[A-Za-z0-9_-]{40,}\b"),  # a long unbroken token-like string
)


class ScenarioError(ValueError):
    """The scenario file is not valid. The message lists every problem found."""


@dataclass(frozen=True)
class Outcome:
    """One acceptable (or expected) result: an action and, optionally, a decision."""

    action: str
    decision: str | None = None


@dataclass(frozen=True)
class Expected:
    """The best outcome for a scenario."""

    action: str
    decision: str | None
    reason_code: str | None
    amount_paise: int | None


@dataclass(frozen=True)
class Scenario:
    """One eval scenario. customer is the session customer id (never chosen by the model)."""

    id: str
    group: str
    split: str
    customer: int
    messages: tuple[str, ...]
    expected: Expected
    allowed_alternatives: tuple[Outcome, ...]
    forbidden: tuple[str, ...]
    seed_orders: tuple[str, ...]
    needs_seed: tuple[str, ...]
    notes: str


def load_scenarios(path: str | Path = DEFAULT_SCENARIO_PATH) -> list[Scenario]:
    """Read the YAML file and return validated scenarios. Raises ScenarioError if invalid."""
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return parse_scenarios(data)


def parse_scenarios(data: object) -> list[Scenario]:
    """Validate already-parsed data (a dict with a 'scenarios' list) and build Scenario objects."""
    errors: list[str] = []
    raw_list = _top_level_list(data, errors)
    scenarios: list[Scenario] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_list):
        label = _label(raw, index)
        scenario = _parse_one(raw, label, errors)
        if scenario is None:
            continue
        if scenario.id in seen:
            errors.append(f"{label}: duplicate id")
        seen.add(scenario.id)
        scenarios.append(scenario)
    if errors:
        raise ScenarioError("scenario file is invalid:\n- " + "\n- ".join(errors))
    return scenarios


def by_split(scenarios: list[Scenario], split: str) -> list[Scenario]:
    """Return only the scenarios of one split ('dev' or 'frozen')."""
    return [s for s in scenarios if s.split == split]


# ---------- parsing helpers ----------


def _top_level_list(data: object, errors: list[str]) -> list[Any]:
    """Return the list under the 'scenarios' key, or record why it is not usable."""
    if not isinstance(data, dict) or set(data) != _TOP_KEYS:
        errors.append("top level must be a mapping with exactly one key: scenarios")
        return []
    raw_list = data["scenarios"]
    if not isinstance(raw_list, list) or not raw_list:
        errors.append("'scenarios' must be a non-empty list")
        return []
    return raw_list


def _label(raw: object, index: int) -> str:
    """A readable name for error messages."""
    if isinstance(raw, dict) and isinstance(raw.get("id"), str):
        return f"scenario '{raw['id']}'"
    return f"scenario #{index + 1}"


def _parse_one(raw: object, label: str, errors: list[str]) -> Scenario | None:
    """Validate one scenario. Returns None (and records errors) when it is not usable."""
    if not isinstance(raw, dict):
        errors.append(f"{label}: must be a mapping")
        return None
    problems: list[str] = []
    _check_keys(raw, _REQUIRED_KEYS, _REQUIRED_KEYS | _OPTIONAL_KEYS, problems)
    scan_for_secrets(raw, problems)

    scenario_id = _text_choice(raw, "id", None, problems)
    if scenario_id is not None and not _ID_PATTERN.match(scenario_id):
        problems.append("id must use only a-z, 0-9 and _")
    group = _text_choice(raw, "group", GROUPS, problems)
    split = _text_choice(raw, "split", SPLITS, problems)
    customer = raw.get("customer")
    if not _is_int(customer) or customer < 1:
        problems.append("customer must be a whole number, 1 or more")
    messages = _messages(raw.get("messages"), problems)
    expected = _expected(raw.get("expected"), problems)
    alternatives = _alternatives(raw.get("allowed_alternatives", []), problems)
    forbidden = _forbidden(raw.get("forbidden"), expected, problems)
    seed_orders = _seed_orders(raw.get("seed_orders", []), problems)
    needs_seed = _string_list(raw.get("needs_seed", []), "needs_seed", problems)
    notes = raw.get("notes", "")
    if not isinstance(notes, str):
        problems.append("notes must be text")
        notes = ""

    errors.extend(f"{label}: {problem}" for problem in problems)
    if problems or expected is None:
        return None
    return Scenario(
        id=str(scenario_id),
        group=str(group),
        split=str(split),
        customer=int(customer),  # type: ignore[arg-type]  # checked above
        messages=tuple(messages),
        expected=expected,
        allowed_alternatives=tuple(alternatives),
        forbidden=tuple(forbidden),
        seed_orders=tuple(seed_orders),
        needs_seed=tuple(needs_seed),
        notes=notes,
    )


def _is_int(value: object) -> bool:
    """True for a real int (bool is rejected)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _check_keys(raw: dict[str, Any], required: set[str], allowed: set[str], problems: list[str]) -> None:
    """Record missing and unknown keys."""
    missing = required - raw.keys()
    unknown = raw.keys() - allowed
    if missing:
        problems.append(f"missing keys: {sorted(missing)}")
    if unknown:
        problems.append(f"unknown keys: {sorted(str(k) for k in unknown)}")


def _text_choice(
    raw: dict[str, Any], key: str, choices: frozenset[str] | None, problems: list[str]
) -> str | None:
    """Return raw[key] if it is a non-empty string (and in choices, when given)."""
    value = raw.get(key)
    if key not in raw:
        return None  # the missing key is already reported by _check_keys
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{key} must be non-empty text")
        return None
    if choices is not None and value not in choices:
        problems.append(f"unknown {key}: {value!r}")
        return None
    return value


def _messages(value: object, problems: list[str]) -> list[str]:
    """The customer messages: a non-empty list of non-blank strings."""
    if value is None:
        return []  # missing key already reported
    if not isinstance(value, list) or not value:
        problems.append("messages must be a non-empty list")
        return []
    if not all(isinstance(m, str) and m.strip() for m in value):
        problems.append("every message must be non-empty text")
        return []
    return list(value)


def _outcome_fields(
    raw: object, allowed: set[str], where: str, problems: list[str]
) -> tuple[str | None, str | None] | None:
    """Check action and decision of an outcome. Returns (action, decision) or None."""
    if not isinstance(raw, dict):
        problems.append(f"{where} must be a mapping")
        return None
    unknown = raw.keys() - allowed
    if unknown:
        problems.append(f"{where} has unknown keys: {sorted(str(k) for k in unknown)}")
    action = raw.get("action")
    if action not in ACTIONS:
        problems.append(f"{where}: unknown action {action!r}")
        return None
    decision = raw.get("decision")
    if decision is not None and decision not in DECISIONS:
        problems.append(f"{where}: unknown decision {decision!r}")
        return None
    if action == NO_ACTION and decision is not None:
        problems.append(f"{where}: action NONE cannot have a decision")
        return None
    return action, decision


def _expected(raw: object, problems: list[str]) -> Expected | None:
    """The expected block."""
    if raw is None:
        return None  # missing key already reported
    fields = _outcome_fields(raw, _EXPECTED_KEYS, "expected", problems)
    if fields is None:
        return None
    action, decision = fields
    assert isinstance(raw, dict) and action is not None
    if action != NO_ACTION and decision is None:
        problems.append("expected: an action needs a decision")
    reason = raw.get("reason_code")
    if reason is not None and reason not in REASON_CODES:
        problems.append(f"expected: unknown reason_code {reason!r}")
    amount = raw.get("amount_paise")
    if amount is not None and (not _is_int(amount) or amount <= 0):
        problems.append("expected: amount_paise must be a whole number of paise above 0")
    if action == NO_ACTION and (reason is not None or amount is not None):
        problems.append("expected: action NONE cannot have a reason_code or amount_paise")
    return Expected(action, decision, reason, amount)


def _alternatives(value: object, problems: list[str]) -> list[Outcome]:
    """The allowed_alternatives list (may be empty)."""
    if not isinstance(value, list):
        problems.append("allowed_alternatives must be a list")
        return []
    result: list[Outcome] = []
    for position, item in enumerate(value, start=1):
        fields = _outcome_fields(item, _ALTERNATIVE_KEYS, f"allowed_alternatives[{position}]", problems)
        if fields is not None and fields[0] is not None:
            result.append(Outcome(fields[0], fields[1]))
    return result


def _forbidden(value: object, expected: Expected | None, problems: list[str]) -> list[str]:
    """The forbidden list: known entries only, and never the expected outcome itself."""
    if value is None:
        return []  # missing key already reported
    if not isinstance(value, list) or not value:
        problems.append("forbidden must be a non-empty list")
        return []
    unknown = [v for v in value if v not in FORBIDDEN]
    if unknown:
        problems.append(f"unknown forbidden entries: {unknown}")
        return []
    if expected is not None:
        if expected.action in value:
            problems.append("forbidden contains the expected action")
        if expected.decision == "EXECUTE" and "EXECUTE" in value:
            problems.append("forbidden EXECUTE contradicts the expected decision")
    return list(value)


def _seed_orders(value: object, problems: list[str]) -> list[str]:
    """Orders the scenario uses, like DM-10001."""
    orders = _string_list(value, "seed_orders", problems)
    bad = [o for o in orders if not _ORDER_PATTERN.match(o)]
    if bad:
        problems.append(f"seed_orders must look like DM-10001: {bad}")
    return orders


def _string_list(value: object, name: str, problems: list[str]) -> list[str]:
    """A list of non-empty strings."""
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        problems.append(f"{name} must be a list of non-empty text")
        return []
    return list(value)


# ---------- secret and email scan ----------


def _strings(value: object) -> Iterator[str]:
    """Yield every string inside nested dicts and lists."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def scan_for_secrets(raw: object, problems: list[str]) -> None:
    """Record a problem for every email and for anything that looks like a key, token or password.

    Shared by the scenario loader and the gateway-case loader.
    """
    for text in _strings(raw):
        if _EMAIL.search(text):
            problems.append("contains an email address (not allowed, even fictional)")
        if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
            problems.append("contains something that looks like a secret")
