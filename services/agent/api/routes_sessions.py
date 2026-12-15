"""Demo sessions and chat turns.

The customer id is chosen once, in POST /api/sessions, and stored on the server. After that it is
read only from the stored session: message bodies have no customer field (extra fields are
rejected). One running turn per session: a second message gets 409 at once (no queueing).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from services.agent.api.deps import State
from services.agent.api.orders_list import OrdersUnavailable, load_order_rows
from services.agent.api.schemas import (
    CreateSessionIn,
    MessageIn,
    MessageOut,
    OrderRowOut,
    SessionOut,
)

ORDERS_UNAVAILABLE = "Your orders cannot be loaded right now"

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.post("", response_model=SessionOut, status_code=201)
def create_session(body: CreateSessionIn, state: State) -> SessionOut:
    """The demo login. Only the configured demo customers are accepted."""
    if body.customer_id not in state.settings.demo_customer_ids:
        raise HTTPException(status_code=422, detail="Unknown demo customer")
    session = state.sessions.create(body.customer_id, state.clock())
    return SessionOut(session_id=session.session_id, customer_id=session.customer_id)


@router.get("/{session_id}/orders", response_model=list[OrderRowOut])
def list_orders(session_id: str, state: State) -> list[OrderRowOut]:
    """The session customer's recent orders (up to 10, newest first). No model is called."""
    stored = state.sessions.get(session_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Session not found")
    try:
        return load_order_rows(state, stored.session)
    except OrdersUnavailable:
        raise HTTPException(status_code=503, detail=ORDERS_UNAVAILABLE) from None


@router.post("/{session_id}/messages", response_model=MessageOut)
def post_message(session_id: str, body: MessageIn, state: State) -> MessageOut:
    """Run one turn for the session's customer and return the reply."""
    stored = state.sessions.get(session_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if not stored.lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Your previous message is still being processed")
    try:
        result = state.runner.run_turn(stored.session, body.text)
    finally:
        stored.lock.release()
    return MessageOut(
        reply=result.reply,
        ended_reason=result.ended_reason.value,
        evidence=list(result.evidence),
        trace=result.trace if state.settings.trace_enabled else None,
    )
