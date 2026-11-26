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

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from services.agent.llm.groq_client import LlmClient
from services.agent.session import Session
from services.agent.settings import AgentSettings
from services.agent.tools.commerce_client import CommerceClient
from services.agent.tools.read_tools import PolicySearcher, ReadTools, ToolContext
from services.agent.tools.results import Recorder, TurnSummary

from .build import build_graph
from .nodes import DOWN_MESSAGE, AgentNodes
from .state import AgentState, EndedReason

MAX_HISTORY_MESSAGES = 12
EMPTY_MESSAGE = "Please type your question and I'll take a look."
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
    ) -> None:
        if now is None:
            from services.agent.clock import now as now  # lazy: that module loads .env at import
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
        if not text.strip():
            return self._finish(
                turn_id, session, started, started_at, EMPTY_MESSAGE, EndedReason.CLARIFY, 0, 0, 0
            )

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
        }
        client: CommerceClient | None = None
        try:
            client = self._new_client()
            ctx = ToolContext(session, client, self._policy, started_at, self._recorder, turn_id)
            nodes = AgentNodes(
                self._llm.for_turn(session.session_id, self._recorder, turn_id),
                ReadTools(ctx),
                self._recorder,
                max_tool_steps=self._llm.settings.max_tool_steps,
                now=started_at,
                session_id=session.session_id,
                turn_id=turn_id,
            )
            state = build_graph(nodes).invoke(state, {"recursion_limit": _RECURSION_LIMIT})
        except Exception:  # noqa: BLE001 - a bug must not leak text; the customer gets a safe message
            state["final_reply"], state["ended_reason"] = DOWN_MESSAGE, EndedReason.LLM_DOWN
        finally:
            if client is not None:
                client.close()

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
    ) -> TurnResult:
        """Write the turn summary (no message text) and build the result."""
        summary = TurnSummary(
            turn_id=turn_id,
            session_id=session.session_id,
            ended_reason=reason.value,
            llm_calls=llm_calls,
            tool_steps=tool_steps,
            tool_calls=tool_calls,
            latency_ms=int((time.perf_counter() - started) * 1000),
            started_at=started_at,
        )
        self._recorder.record_turn(summary)
        return TurnResult(reply, reason, summary)
