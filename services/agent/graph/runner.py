"""Run one customer turn: fresh client and tools, the graph, the in-memory conversation store.

Per turn we build a new CommerceClient and ReadTools (their call log and ownership
cache are per turn) and close the client in a finally. The PolicyRetriever and the
LlmClient are created ONCE at startup and passed in.

The session (and so the customer id) comes from server code. Between turns we keep
only user/assistant text, the order in focus and the last few messages. In M5 this
store moves to the database (conversations and messages tables).
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy.orm import Session as DbSession

from services.agent.actions.evidence import EvidenceBuilder
from services.agent.actions.executor import Executor
from services.agent.actions.service import ActionService
from services.agent.api.evidence import build_evidence_lines
from services.agent.api.schemas import TraceOut
from services.agent.api.trace import build_trace
from services.agent.gateway.models import PolicyConfig
from services.agent.llm.groq_client import LlmClient
from services.agent.session import Session
from services.agent.settings import AgentSettings
from services.agent.tools.commerce_client import CommerceClient
from services.agent.tools.read_tools import PolicySearcher, ReadTools, ToolContext
from services.agent.tools.results import Recorder, TurnSummary

from .build import build_graph
from .guard import EMPTY_MESSAGE, check_user_message
from .injection import flag_and_log
from .nodes import DOWN_MESSAGE, AgentNodes
from .state import AgentState, EndedReason

MAX_HISTORY_MESSAGES = 12
_RECURSION_LIMIT = 40  # more than the longest possible path (about 16 steps)


@dataclass(frozen=True)
class Conversation:
    """What we remember between turns of one conversation."""

    messages: tuple[BaseMessage, ...] = ()  # user and assistant text only
    focus_order_id: str | None = None


class ConversationStore:
    """In-memory conversations keyed by session_id (thread-safe)."""

    def __init__(self, max_messages: int = MAX_HISTORY_MESSAGES) -> None:
        self._max = max_messages
        self._items: dict[str, Conversation] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> Conversation:
        """The stored conversation, or an empty one."""
        with self._lock:
            return self._items.get(session_id, Conversation())

    def save(self, session_id: str, messages: list[BaseMessage], focus: str | None) -> None:
        """Keep only user/assistant text, the last few messages, starting with a user message."""
        text_only = [
            m
            for m in messages
            if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)
        ]
        kept = text_only[-self._max :]
        while kept and not isinstance(kept[0], HumanMessage):
            kept.pop(0)
        with self._lock:
            self._items[session_id] = Conversation(tuple(kept), focus)


@dataclass(frozen=True)
class TurnResult:
    """What a turn gives back to the caller."""

    reply: str
    ended_reason: EndedReason
    summary: TurnSummary
    evidence: tuple[str, ...] = ()  # code-written lines from this turn's own tool results
    trace: TraceOut | None = None  # codes and statuses of this turn, built by code


def commerce_factory(settings: AgentSettings) -> Callable[[], CommerceClient]:
    """A factory that makes a fresh CommerceClient for every turn."""
    return lambda: CommerceClient(settings)


class AgentRunner:
    """Runs turns. Create one at startup with the shared LlmClient and PolicyRetriever."""

    def __init__(
        self,
        llm: LlmClient,
        policy: PolicySearcher,
        new_commerce_client: Callable[[], CommerceClient],
        recorder: Recorder,
        store: ConversationStore | None = None,
        now: Callable[[], datetime] | None = None,
        new_turn_id: Callable[[], str] | None = None,
        db_factory: Callable[[], DbSession] | None = None,
        policy_config: PolicyConfig | None = None,
    ) -> None:
        """Create the runner. `db_factory` and `policy_config` switch actions on.

        Without them the agent has no ActionService: a proposal gets the "can't check right
        now" outcome and list_my_requests is unavailable (this keeps read-only uses working).
        """
        if now is None:
            from services.agent.clock import now as now  # lazy: that module loads .env at import
        self._db_factory = db_factory
        self._policy_config = policy_config
        self._llm = llm
        self._policy = policy
        self._new_client = new_commerce_client
        self._recorder = recorder
        self.store = store or ConversationStore()
        self._now = now
        self._new_turn_id = new_turn_id or (lambda: uuid.uuid4().hex[:12])

    def run_turn(self, session: Session, text: str) -> TurnResult:
        """Handle one customer message and return the reply. Never raises for tool or LLM errors."""
        started = time.perf_counter()
        started_at = self._now()
        turn_id = self._new_turn_id()
        guard = check_user_message(text)
        if not guard.ok:  # empty, or too long: a fixed reply, no graph, nothing saved
            return self._finish(
                turn_id,
                session,
                started,
                started_at,
                guard.reply or EMPTY_MESSAGE,
                EndedReason.CLARIFY,
                0,
                0,
                0,
            )
        text = guard.clean_text
        flag_and_log(text, "customer_message")  # log only: the result changes nothing

        conversation = self.store.get(session.session_id)
        state: AgentState = {
            "messages": [*conversation.messages, HumanMessage(content=text)],
            "session": session,
            "focus_order_id": conversation.focus_order_id,
            "tool_results": [],
            "tool_steps": 0,
            "llm_calls": 0,
            "final_reply": None,
            "ended_reason": None,
            "proposal": None,
            "outcome": None,
            "model_text": None,
            "promise_replaced": False,
        }
        client: CommerceClient | None = None
        db: DbSession | None = None
        llm_turn: Any = None  # the turn's LLM budget; routed turns also carry provider counters
        try:
            client = self._new_client()
            db = self._db_factory() if self._db_factory is not None else None
            actions = self._new_action_service(client, started_at) if db is not None else None
            ctx = ToolContext(
                session, client, self._policy, started_at, self._recorder, turn_id, db=db
            )
            llm_turn = self._llm.for_turn(session.session_id, self._recorder, turn_id)
            nodes = AgentNodes(
                llm_turn,
                ReadTools(ctx),
                self._recorder,
                max_tool_steps=self._llm.settings.max_tool_steps,
                now=started_at,
                session_id=session.session_id,
                turn_id=turn_id,
                actions=actions,
                db=db,
            )
            state = build_graph(nodes).invoke(state, {"recursion_limit": _RECURSION_LIMIT})
        except Exception:  # noqa: BLE001 - a bug must not leak text; the customer gets a safe message
            state["final_reply"], state["ended_reason"] = DOWN_MESSAGE, EndedReason.LLM_DOWN
        finally:
            _close_quietly(db, client)

        reply = state["final_reply"] or DOWN_MESSAGE
        reason = state["ended_reason"] or EndedReason.LLM_DOWN
        self.store.save(
            session.session_id,
            [*conversation.messages, HumanMessage(content=text), AIMessage(content=reply)],
            state["focus_order_id"],
        )
        return self._finish(
            turn_id,
            session,
            started,
            started_at,
            reply,
            reason,
            state["llm_calls"],
            state["tool_steps"],
            len(state["tool_results"]),
            promise_replaced=state["promise_replaced"],
            decision_made=state["outcome"] is not None,
            llm_turn=llm_turn,
            gateway_decision=_gateway_decision(state["outcome"]),
            evidence=tuple(build_evidence_lines(state["tool_results"])),
            tool_results=state["tool_results"],
            proposal=state["proposal"],
            outcome=state["outcome"],
        )

    def _new_action_service(
        self, client: CommerceClient, started_at: datetime
    ) -> ActionService | None:
        """A per-turn ActionService on this turn's fresh Commerce client (None if not configured).

        The clock is the turn's fixed time. The Executor stays the only writer to Commerce.
        """
        if self._policy_config is None:
            return None
        clock = lambda: started_at  # noqa: E731 - one fixed reading for the whole turn
        return ActionService(
            EvidenceBuilder(client, self._policy_config, clock),
            Executor(client, clock),
            self._policy_config,
            clock,
        )

    def _finish(
        self,
        turn_id: str,
        session: Session,
        started: float,
        started_at: datetime,
        reply: str,
        reason: EndedReason,
        llm_calls: int,
        tool_steps: int,
        tool_calls: int,
        promise_replaced: bool = False,
        decision_made: bool = False,
        llm_turn: Any = None,
        gateway_decision: str | None = None,
        evidence: tuple[str, ...] = (),
        tool_results: Any = (),
        proposal: Any = None,
        outcome: Any = None,
    ) -> TurnResult:
        """Write the turn summary (no message text) and build the result.

        The provider fields come from the turn object when it has them (a routed turn);
        a plain LlmTurn, or no turn at all, gives the defaults.
        """
        summary = TurnSummary(
            turn_id=turn_id,
            session_id=session.session_id,
            ended_reason=reason.value,
            llm_calls=llm_calls,
            tool_steps=tool_steps,
            tool_calls=tool_calls,
            latency_ms=int((time.perf_counter() - started) * 1000),
            started_at=started_at,
            promise_replaced=promise_replaced,
            decision_made=decision_made,
            provider_attempts=getattr(llm_turn, "provider_attempts", 0),
            fallbacks=getattr(llm_turn, "fallbacks", 0),
            final_provider=getattr(llm_turn, "final_provider", None),
            final_model=getattr(llm_turn, "final_model", None),
            gateway_decision=gateway_decision,
        )
        self._recorder.record_turn(summary)
        limit = None if self._policy_config is None else self._policy_config.auto_limit_per_action_paise
        trace = build_trace(summary, tool_results, proposal, outcome, limit)
        return TurnResult(reply, reason, summary, evidence, trace)


def _gateway_decision(outcome: Any) -> str | None:
    """The Gateway's decision name for this turn, or None (no outcome, or Commerce was unreachable)."""
    decision = getattr(outcome, "decision", None)
    return decision.value if decision is not None else None


def _close_quietly(db: DbSession | None, client: CommerceClient | None) -> None:
    """End the turn's resources on every exit: roll back and close the DB session, close the client.

    ActionService commits its own work, so the rollback only discards anything left open.
    A failure while closing one must not stop the other or reach the customer.
    """
    if db is not None:
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            pass
        try:
            db.close()
        except Exception:  # noqa: BLE001
            pass
    if client is not None:
        client.close()
