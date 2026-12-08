"""Setup for eval runs (M7-2 task 2): run context, prior claims, clean check, breaker reset, guards.

Nothing here is wired into the CLI yet. Functions that need a database, a network or a router take
it as an argument, so tests can pass fakes. Messages and results use FIXED reason codes only: no
customer data, no URLs, no keys, no exception text.

What makes a run clean (no database reset between runs):
  - every (scenario, repeat) has its OWN customer and orders (the seed copies), so rows of one run
    are never seen by another;
  - the clean check refuses a run whose customer already has action rows (a retry or an interrupted
    run); the only allowed rows are the scenario's prior claims.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from scripts.smoke_env import (
    MARKER_ORDER,
    SMOKE_COMMERCE_PORT,
    SmokeGuardError,
    check_commerce_base_url,
    marker_ok,
)
from services.agent.db import repository
from services.agent.db.models import ActionRequestRecord
from services.agent.evals.run_plan import validate_mode
from services.agent.evals.scenarios import Scenario
from services.agent.evals.seed import (
    PriorClaim,
    ids_for_repeat,
    prior_claims_for_repeat,
    rewrite_text,
)
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Decision,
    GatewayDecision,
    ReasonCode,
)
from services.agent.settings import ROUTE_NODES

# ---------- fixed reason codes ----------

OK = "ok"
DIRTY_ROWS = "dirty_rows"  # the customer has action rows that are not the scenario's prior claims
PRIOR_CLAIM_MISSING = "prior_claim_missing"  # not dirty, but setup was not done
MARKER_MISSING = "marker_missing"
MARKER_CHECK_FAILED = "marker_check_failed"
COMMERCE_URL_REFUSED = "commerce_url_refused"
COMMERCE_UNREACHABLE = "commerce_unreachable"
COMMERCE_BAD_STATUS = "commerce_bad_status"
PROVIDER_KEY_MISSING = "provider_key_missing"

PRIOR_CLAIM_DECISION_CODE = ReasonCode.OTP_VERIFIED_DELIVERY  # a review reason, for the stored row only


@dataclass(frozen=True)
class CheckResult:
    """The answer of a check: ok or not, a FIXED code, and a short detail (counts or provider names only)."""

    ok: bool
    code: str
    detail: str = ""


def _ok() -> CheckResult:
    return CheckResult(True, OK)


# ---------- 1. the run context ----------


@dataclass(frozen=True)
class RunContext:
    """One run of one scenario in one repeat, with the ids of that repeat's own copy."""

    scenario_id: str
    repeat: int
    customer_id: int
    order_ids: tuple[str, ...]
    messages: tuple[str, ...]
    prior_claims: tuple[PriorClaim, ...]  # earlier claims of this customer to insert first


def build_run_context(scenario: Scenario, repeat: int) -> RunContext:
    """Map a scenario to repeat `repeat`: customer, orders and messages (only whole base order ids change).

    Raises ValueError for a repeat that is not 1, 2 or 3.
    """
    ids = ids_for_repeat(scenario.customer, scenario.seed_orders, repeat)
    claims = tuple(c for c in prior_claims_for_repeat(repeat) if c.customer_id == ids.customer_id)
    return RunContext(
        scenario_id=scenario.id,
        repeat=repeat,
        customer_id=ids.customer_id,
        order_ids=ids.order_ids,
        messages=tuple(rewrite_text(message, repeat) for message in scenario.messages),
        prior_claims=claims,
    )


# ---------- 2. prior claims ----------


def _claim_request(claim: PriorClaim) -> ActionRequest:
    return ActionRequest(
        action_type=ActionType(claim.action),
        order_id=claim.order_id,
        amount_paise=claim.amount_paise,
        reason=claim.reason,
    )


def _claim_exists(db: Session, customer_id: int, claim: PriorClaim) -> bool:
    stmt = select(ActionRequestRecord.id).where(
        ActionRequestRecord.customer_id == customer_id,
        ActionRequestRecord.order_id == claim.order_id,
        ActionRequestRecord.action_type == ActionType(claim.action),
        ActionRequestRecord.reason == claim.reason,
    )
    return db.scalar(stmt.limit(1)) is not None


def ensure_prior_claims(db: Session, context: RunContext, now: datetime) -> int:
    """Insert the scenario's earlier claims (if not there yet) and commit. Returns how many were inserted.

    The row is stored through repository.create_action_request with created_at = now minus the
    claim's age, and a NEEDS_APPROVAL decision (so it is PENDING_APPROVAL: it counts as a claim,
    and it does not count toward the auto-executed money total). Safe to call again.
    """
    inserted = 0
    for claim in context.prior_claims:
        if _claim_exists(db, context.customer_id, claim):
            continue
        request = _claim_request(claim)
        decision = GatewayDecision(
            Decision.NEEDS_APPROVAL, (PRIOR_CLAIM_DECISION_CODE,), request.idempotency_key()
        )
        repository.create_action_request(
            db,
            customer_id=context.customer_id,
            request=request,
            decision=decision,
            now=now - timedelta(days=claim.days_ago),
        )
        inserted += 1
    if inserted:
        db.commit()
    return inserted


# ---------- 3. the clean check ----------


def check_run_clean(db: Session, context: RunContext) -> CheckResult:
    """Zero action rows for the customer, except the scenario's own prior claims. Read-only.

    dirty_rows: some row is not an expected prior claim (an earlier run or an interrupted run left it):
    the run must be refused. prior_claim_missing: nothing extra, but a prior claim was not inserted yet.
    """
    rows = db.execute(
        select(
            ActionRequestRecord.action_type,
            ActionRequestRecord.order_id,
            ActionRequestRecord.reason,
            ActionRequestRecord.amount_paise,
        ).where(ActionRequestRecord.customer_id == context.customer_id)
    ).all()
    found = Counter((ActionType(r[0]).value, r[1], r[2], r[3]) for r in rows)
    expected = Counter((c.action, c.order_id, c.reason, c.amount_paise) for c in context.prior_claims)
    extra = sum((found - expected).values())
    if extra:
        return CheckResult(False, DIRTY_ROWS, f"extra_rows={extra}")
    if found != expected:
        return CheckResult(False, PRIOR_CLAIM_MISSING)
    return _ok()


# ---------- 4. the breaker reset ----------


def reset_breaker(client: Any) -> tuple[str, ...]:
    """Close the circuit breaker for every provider of a routed client. Call at every run start.

    Uses only the public CircuitBreaker.record_success and RoutedLlmClient.route_for. A plain
    (single-provider) client has no breaker: nothing happens and () is returned.
    Returns the provider names that were reset.
    """
    breaker = getattr(client, "breaker", None)
    if breaker is None:
        return ()
    names = tuple(
        dict.fromkeys(c.name for node in ROUTE_NODES for c in client.route_for(node))
    )
    for name in names:
        breaker.record_success(name)
    return names


# ---------- 5. fresh start ----------


def should_apply_seed(results_file_exists: bool, fresh_flag: bool) -> bool:
    """The eval seed is applied only on a fresh start: no results file yet, or an explicit --fresh."""
    return fresh_flag or not results_file_exists


def fresh_start(apply: Callable[[], dict[str, int]] | None = None) -> dict[str, int]:
    """Apply the eval seed ONCE (all 3 copies). Returns row counts. Never call this on resume.

    apply_eval_seed has its own guards (smoke database, localhost, port 8003, marker). A guard
    failure raises SmokeGuardError, whose text never holds a URL or credentials.
    """
    if apply is None:
        from services.agent.evals.seed import apply_eval_seed

        apply = apply_eval_seed
    return apply()


# ---------- 6. real-run guards (return a fixed code) ----------


def check_marker(engine: Engine) -> CheckResult:
    """Read-only: the smoke marker is on the marker order's shipment."""
    try:
        with engine.connect() as conn:
            awb = conn.scalar(
                text("SELECT awb FROM commerce.shipments WHERE order_id = :o"), {"o": MARKER_ORDER}
            )
    except Exception:  # noqa: BLE001 - the text could hold a URL or a password
        return CheckResult(False, MARKER_CHECK_FAILED)
    return _ok() if marker_ok(awb) else CheckResult(False, MARKER_MISSING)


def _http_status(url: str, timeout_s: float) -> int:
    """GET a URL and return the status code (the default getter of check_commerce_health)."""
    import httpx

    return httpx.get(url, timeout=timeout_s).status_code


def check_commerce_health(
    base_url: str | None,
    get: Callable[[str, float], int] | None = None,
    timeout_s: float = 5.0,
) -> CheckResult:
    """Commerce answers GET /healthz with 200 on this computer, port 8003."""
    try:
        check_commerce_base_url(base_url)
    except SmokeGuardError:
        return CheckResult(False, COMMERCE_URL_REFUSED, f"port={SMOKE_COMMERCE_PORT}")
    url = (base_url or "").rstrip("/") + "/healthz"
    try:
        status = (get or _http_status)(url, timeout_s)
    except Exception:  # noqa: BLE001 - never echo the error text
        return CheckResult(False, COMMERCE_UNREACHABLE)
    return _ok() if status == 200 else CheckResult(False, COMMERCE_BAD_STATUS, f"status={status}")


_PROVIDER_VARIABLES: dict[str, tuple[str, ...]] = {
    "groq": ("GROQ_API_KEY", "GROQ_MODEL"),
    "gemini": ("GEMINI_API_KEY", "GEMINI_MODEL"),
}
_PROVIDERS_FOR_MODE: dict[str, tuple[str, ...]] = {"single": ("groq",), "routed": ("groq", "gemini")}


def check_provider_keys(mode: str, env: Mapping[str, str] | None = None) -> CheckResult:
    """The key and model of every provider the mode needs are set. Values are never printed.

    The detail lists provider NAMES only. Pass the environment AFTER the settings loaders have run
    (they load .env themselves); this function never reads .env.
    """
    validate_mode(mode)
    source = os.environ if env is None else env
    missing = [
        name
        for name in _PROVIDERS_FOR_MODE[mode]
        if not all((source.get(var) or "").strip() for var in _PROVIDER_VARIABLES[name])
    ]
    if missing:
        return CheckResult(False, PROVIDER_KEY_MISSING, ",".join(missing))
    return _ok()


def run_guards(
    mode: str,
    engine: Engine,
    commerce_base_url: str | None,
    env: Mapping[str, str] | None = None,
    get: Callable[[str, float], int] | None = None,
) -> Sequence[CheckResult]:
    """All real-run guards, stopping at the first failure. Returns the results in order."""
    results: list[CheckResult] = []
    for check in (
        lambda: check_provider_keys(mode, env),
        lambda: check_marker(engine),
        lambda: check_commerce_health(commerce_base_url, get),
    ):
        result = check()
        results.append(result)
        if not result.ok:
            break
    return results
