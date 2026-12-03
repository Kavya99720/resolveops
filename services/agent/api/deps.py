"""Shared state and FastAPI dependencies of the Agent API, including the ops authentication.

OPS AUTH IS DEMO-GRADE AND NOT FOR PRODUCTION. How it works:
1. A server-side OPS_API_KEY (environment / .env, never in code) must be set. If it is not, every
   ops endpoint answers 503 ("not configured"): it fails closed and is never open.
2. The caller sends it in the X-Ops-Key header. It is compared in constant time (SHA-256 digests
   with secrets.compare_digest). It is never logged, echoed or returned.
3. The caller also sends an X-Ops-User label (1 to 60 characters). It becomes `decided_by`.
4. A role never comes from chat text, and a customer session id is not an ops credential.
Known limits (accepted for the demo): one shared secret, no per-user identity, no rotation and no
lockout after wrong guesses, so the key must be long and random.

THE DEMO LOGIN (POST /api/sessions) IS OPEN BY DESIGN: anyone who can reach the API may pick any
demo customer. That is demo-grade too. For M6: the ops UI must ask the operator to TYPE the ops key
and must never bundle it (not in the JavaScript, not in a build-time variable, not in the repo).

Per-request resources (DB session, Commerce client, ActionService) are created in generator
dependencies and closed on every exit. The PolicyRetriever, LLM client and policy config are
created once, in the app's lifespan (see app.py).
"""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy.orm import Session as DbSession

from services.agent.actions.evidence import EvidenceBuilder
from services.agent.actions.executor import Executor
from services.agent.actions.service import ActionService
from services.agent.api.session_store import SessionStore
from services.agent.gateway.models import PolicyConfig
from services.agent.graph.runner import AgentRunner
from services.agent.settings import ApiSettings
from services.agent.tools.commerce_client import CommerceClient
from services.agent.tools.results import LlmCallRecord, ToolCallRecord, TurnSummary

log = logging.getLogger("services.agent.api")

OPS_LABEL = re.compile(r"[A-Za-z0-9 ._@-]{1,60}")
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


@dataclass(frozen=True)
class OpsUser:
    """The operator behind an ops request. `label` is the validated X-Ops-User value."""

    label: str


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
    return AppState(runner, settings, SessionStore(), db_factory, new_client, policy_config, clock)


def get_state(request: Request) -> AppState:
    """The app's shared state (set in the lifespan)."""
    state: AppState = request.app.state.agent
    return state


State = Annotated[AppState, Depends(get_state)]


def _same_secret(given: str, expected: str) -> bool:
    """Constant-time comparison that also hides the length (compares SHA-256 digests)."""
    return secrets.compare_digest(
        hashlib.sha256(given.encode("utf-8")).digest(),
        hashlib.sha256(expected.encode("utf-8")).digest(),
    )


def require_ops(
    state: State,
    x_ops_key: Annotated[str | None, Header()] = None,
    x_ops_user: Annotated[str | None, Header()] = None,
) -> OpsUser:
    """Check the ops key and the operator label. See the module docstring for the rules."""
    expected = state.settings.ops_api_key
    if not expected:
        raise HTTPException(status_code=503, detail="Ops access is not configured")
    if not x_ops_key or not _same_secret(x_ops_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing ops key")
    label = (x_ops_user or "").strip()
    if not OPS_LABEL.fullmatch(label):
        raise HTTPException(status_code=400, detail="Invalid X-Ops-User")
    return OpsUser(label)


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
OpsService = Annotated[ActionService, Depends(ops_service)]
OpsUserDep = Annotated[OpsUser, Depends(require_ops)]
