"""Shared state and FastAPI dependencies of the Agent API, including the ops authentication.

OPS AUTH: each operator has their own account (services/agent/auth). How a request is checked:
1. The caller sends `Authorization: Bearer <token>`, the token from POST /api/ops/auth/login.
   The token is in the page's memory, never a cookie, so the browser cannot attach it to a
   forged cross-site request (no CSRF token is needed; add one before ever using cookies).
2. The server looks the token up (only its hash is stored). Unknown, expired, signed-out and
   switched-off all give the same 401. The identity (username, role) comes from the database.
3. Reading the queue needs any role. Approve and deny need the `approver` role (403 otherwise).
4. `decided_by` in approvals and the audit log is the signed-in username, set by the server.
A role never comes from chat text, and a customer session id is not an operator token.
Known limits: no multi-factor sign-in and no per-IP throttle (lockout is per account).

THE DEMO LOGIN (POST /api/sessions) IS OPEN BY DESIGN: anyone who can reach the API may pick any
demo customer. That is demo-grade; the customer side is not part of the operator accounts.

Per-request resources (DB session, Commerce client, ActionService) are created in generator
dependencies and closed on every exit. The PolicyRetriever, LLM client and policy config are
created once, in the app's lifespan (see app.py).
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy.orm import Session as DbSession

from services.agent.actions.evidence import EvidenceBuilder
from services.agent.actions.executor import Executor
from services.agent.actions.service import ActionService
from services.agent.api.session_store import SessionStore
from services.agent.auth.operators import AuthPolicy, OperatorIdentity, authenticate
from services.agent.gateway.models import PolicyConfig
from services.agent.graph.runner import AgentRunner
from services.agent.settings import ApiSettings
from services.agent.tools.commerce_client import CommerceClient
from services.agent.tools.results import LlmCallRecord, ToolCallRecord, TurnSummary

log = logging.getLogger("services.agent.api")

MAX_KEPT_RECORDS = 1000


class BoundedRecorder:
    """A Recorder that keeps only the latest records, so a long-running server does not grow."""

    def __init__(self, keep: int = MAX_KEPT_RECORDS) -> None:
        self.records: deque[ToolCallRecord] = deque(maxlen=keep)
        self.llm_records: deque[LlmCallRecord] = deque(maxlen=keep)
        self.turn_records: deque[TurnSummary] = deque(maxlen=keep)

    def record(self, record: ToolCallRecord) -> None:
        """Keep a tool call record."""
        self.records.append(record)

    def record_llm(self, record: LlmCallRecord) -> None:
        """Keep an LLM call record."""
        self.llm_records.append(record)

    def record_turn(self, summary: TurnSummary) -> None:
        """Keep a turn summary."""
        self.turn_records.append(summary)


@dataclass
class AppState:
    """Everything the routes need. Built once at startup (or by a test)."""

    runner: AgentRunner
    settings: ApiSettings
    sessions: SessionStore
    db_factory: Callable[[], DbSession]
    new_commerce_client: Callable[[], CommerceClient]
    policy_config: PolicyConfig
    clock: Callable[[], datetime]
    # Operator sign-ins (expiry, lockout) must use REAL time. `clock` is the fixed demo clock
    # (2026-11-20 unless USE_REAL_CLOCK=1), under which a session would never expire.
    auth_clock: Callable[[], datetime] | None = None

    def auth_now(self) -> datetime:
        """Real time for sign-ins (falls back to `clock` only in tests that do not set auth_clock)."""
        return (self.auth_clock or self.clock)()


def build_real_state(settings: ApiSettings) -> AppState:
    """Create the real, shared pieces once. Slow on the first run (embedding model download)."""
    # Imported here so that importing the API module stays light (tests never call this).
    from services.agent.clock import now as clock
    from services.agent.db.base import make_session_factory
    from services.agent.gateway.config import load_policy_config
    from services.agent.graph.runner import commerce_factory
    from services.agent.llm.router import build_llm_client
    from services.agent.ops.recorder import DbRecorder
    from services.agent.rag.chunker import load_policy_chunks
    from services.agent.rag.retriever import FastEmbedEmbedder, PolicyRetriever
    from services.agent.settings import load_route_settings, load_settings
    from services.agent.tools.read_tools import TOOL_SPECS

    route_settings = load_route_settings()
    commerce_settings = load_settings()
    policy_config = load_policy_config()
    policy = PolicyRetriever(load_policy_chunks(), FastEmbedEmbedder())
    llm = build_llm_client(route_settings, TOOL_SPECS)  # plain client for one provider, routed for two
    db_factory = make_session_factory()
    new_client = commerce_factory(commerce_settings)
    # The database is always configured here (make_session_factory needs DATABASE_URL), so the
    # recorder also stores each turn's measurements. The in-memory view works as before.
    recorder = DbRecorder(BoundedRecorder(), db_factory)
    runner = AgentRunner(
        llm,
        policy,
        new_client,
        recorder,
        now=clock,
        db_factory=db_factory,
        policy_config=policy_config,
    )
    return AppState(
        runner,
        settings,
        SessionStore(),
        db_factory,
        new_client,
        policy_config,
        clock,
        auth_clock=lambda: datetime.now(UTC),
    )


def get_state(request: Request) -> AppState:
    """The app's shared state (set in the lifespan)."""
    state: AppState = request.app.state.agent
    return state


State = Annotated[AppState, Depends(get_state)]


def close_db(db: DbSession) -> None:
    """Roll back and close a DB session; a failure here must not hide the real result."""
    for step in (db.rollback, db.close):
        try:
            step()
        except Exception as exc:  # noqa: BLE001
            log.error("closing the database session failed: %s", type(exc).__name__)


def ops_db(state: State) -> Iterator[DbSession]:
    """One DB session per ops request, always closed."""
    db = state.db_factory()
    try:
        yield db
    finally:
        close_db(db)


def ops_service(state: State, db: Annotated[DbSession, Depends(ops_db)]) -> Iterator[ActionService]:
    """An ActionService on a fresh Commerce client, for approve and deny. The client is always closed."""
    client = state.new_commerce_client()
    try:
        clock = state.clock
        yield ActionService(
            EvidenceBuilder(client, state.policy_config, clock),
            Executor(client, clock),
            state.policy_config,
            clock,
        )
    finally:
        client.close()


OpsDb = Annotated[DbSession, Depends(ops_db)]

SIGN_IN_REQUIRED = "Sign in required"
CANNOT_DECIDE = "Your role cannot approve or deny"


def auth_policy(state: AppState) -> AuthPolicy:
    """The sign-in rules from the settings."""
    cfg = state.settings
    return AuthPolicy(
        session_ttl=timedelta(seconds=cfg.ops_session_ttl_s),
        max_failed=cfg.ops_max_failed_logins,
        lockout=timedelta(seconds=cfg.ops_lockout_s),
    )


def bearer_token(authorization: str | None) -> str | None:
    """The token from `Authorization: Bearer <token>`, or None if the header is missing or odd."""
    if not authorization:
        return None
    scheme, _, token = authorization.partition(" ")
    token = token.strip()
    return token if scheme.lower() == "bearer" and token else None


def require_ops(
    state: State,
    db: OpsDb,
    authorization: Annotated[str | None, Header()] = None,
) -> OperatorIdentity:
    """Any signed-in operator. One fixed 401 for every kind of failure."""
    token = bearer_token(authorization)
    found = authenticate(db, token, state.auth_now()) if token else None
    if found is None:
        raise HTTPException(status_code=401, detail=SIGN_IN_REQUIRED)
    return found[0]


OpsUserDep = Annotated[OperatorIdentity, Depends(require_ops)]


def require_approver(user: OpsUserDep) -> OperatorIdentity:
    """A signed-in operator whose role may approve and deny."""
    if not user.can_decide:
        raise HTTPException(status_code=403, detail=CANNOT_DECIDE)
    return user


ApproverDep = Annotated[OperatorIdentity, Depends(require_approver)]
OpsService = Annotated[ActionService, Depends(ops_service)]
