"""A fake world for the Agent API tests: scripted chat model, fake Commerce (fake_shop.Shop),
in-memory SQLite agent database, and an app built with create_app(build_state=...).

No real model, no network, no Postgres. Test modules import this file as `api_world`.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

from fake_shop import ORDER_ID, Shop, make_commerce
from fakes import FakeChatModel, FakeClock, FakeSearcher
from sqlalchemy import create_engine
from sqlalchemy.orm import Session as DbSession
from sqlalchemy.pool import StaticPool

from services.agent.actions.evidence import EvidenceBuilder
from services.agent.actions.executor import Executor
from services.agent.actions.proposals import ProposalInput
from services.agent.actions.service import ActionService
from services.agent.api.app import create_app
from services.agent.api.deps import AppState, BoundedRecorder
from services.agent.api.session_store import SessionStore
from services.agent.auth.operators import start_session
from services.agent.auth.passwords import hash_password
from services.agent.db.base import Base
from services.agent.db.models import OperatorRecord, OperatorRole
from services.agent.gateway.models import ActionType, RequestReason
from services.agent.graph.runner import AgentRunner, ConversationStore
from services.agent.llm.groq_client import LlmClient
from services.agent.settings import ApiSettings, LlmSettings
from services.agent.tools.read_tools import TOOL_SPECS

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
# Operator test accounts. The hash uses a tiny scrypt cost so building a world stays fast.
APPROVER_NAME = "ops-user-1"
VIEWER_NAME = "viewer-1"
OPERATOR_PASSWORD = "correct-horse-battery-staple"
OPS_TOKEN = "test-approver-token-0123456789abcdef"  # a live session of the approver
VIEWER_TOKEN = "test-viewer-token-0123456789abcdef"  # a live session of the viewer
OPS_HEADERS = {"Authorization": f"Bearer {OPS_TOKEN}"}
VIEWER_HEADERS = {"Authorization": f"Bearer {VIEWER_TOKEN}"}
FAST_HASH = hash_password(OPERATOR_PASSWORD, n=16)
CORS_ORIGIN = "http://localhost:5173"


def build_world(
    cfg: Any,
    script: list[Any] | None = None,
    *,
    shop: Shop | None = None,
) -> SimpleNamespace:
    """The app plus handles on everything a test wants to look at."""
    shop = shop or Shop()
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    ).execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(engine)
    dbs: list[DbSession] = []
    clients: list[Any] = []

    def new_db() -> DbSession:
        session = DbSession(engine, expire_on_commit=False)
        dbs.append(session)
        return session

    def new_client() -> Any:
        client = make_commerce(shop)
        clients.append(client)
        return client

    clock = FakeClock()
    model = FakeChatModel(script)
    llm = LlmClient(
        model,
        LlmSettings(model="test-model", api_key="k"),
        TOOL_SPECS,
        clock=clock,
        sleep=clock.sleep,
        jitter=lambda: 0.0,
        now=lambda: NOW,
    )
    counter = iter(range(1, 10_000))
    runner = AgentRunner(
        llm,
        FakeSearcher(),
        new_client,
        BoundedRecorder(),
        ConversationStore(),
        now=lambda: NOW,
        new_turn_id=lambda: f"turn-{next(counter)}",
        db_factory=new_db,
        policy_config=cfg,
    )
    settings = ApiSettings(cors_origin=CORS_ORIGIN)
    _seed_operators(engine)
    state = AppState(runner, settings, SessionStore(), new_db, new_client, cfg, lambda: NOW)
    app = create_app(build_state=lambda: state, api_settings=settings)
    return SimpleNamespace(
        app=app, state=state, shop=shop, engine=engine, model=model, dbs=dbs, clients=clients, cfg=cfg
    )


def _seed_operators(engine: Any) -> None:
    """One approver and one viewer, each with a live session (tokens above)."""
    with DbSession(engine) as db:
        for name, role, token in (
            (APPROVER_NAME, OperatorRole.APPROVER, OPS_TOKEN),
            (VIEWER_NAME, OperatorRole.VIEWER, VIEWER_TOKEN),
        ):
            operator = OperatorRecord(
                username=name,
                password_hash=FAST_HASH,
                role=role,
                is_active=True,
                failed_attempts=0,
                created_at=NOW,
            )
            db.add(operator)
            db.commit()
            start_session(db, operator, NOW, timedelta(hours=8), token)


def seed(world: SimpleNamespace, proposal: ProposalInput, *, session_id: str = "sess-seed") -> int:
    """Submit a proposal straight to ActionService (no chat) and return the new action id."""
    commerce = make_commerce(world.shop)
    other = make_commerce(world.shop)
    try:
        service = ActionService(
            EvidenceBuilder(commerce, world.cfg, lambda: NOW),
            Executor(other, lambda: NOW),
            world.cfg,
            lambda: NOW,
        )
        with DbSession(world.engine) as db:
            outcome = service.submit(db, session_id, f"turn-{session_id}", 1, proposal)
            assert outcome.action_request_id is not None
            return outcome.action_request_id
    finally:
        commerce.close()
        other.close()


def refund_needing_review() -> ProposalInput:
    """A refund for a reason with no rule of its own: the Gateway sends it to a human."""
    return ProposalInput(
        action_type=ActionType.REQUEST_REFUND, order_id=ORDER_ID, reason=RequestReason.OTHER
    )


def escalation() -> ProposalInput:
    """An escalation: always goes to a human."""
    return ProposalInput(action_type=ActionType.ESCALATE_TO_HUMAN)
