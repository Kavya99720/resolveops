"""The "your recent orders" list: facts about the session customer's own orders, built by code.

It runs the real read tools (list_my_orders, then get_order for each row), so the same ownership
rules apply as in chat: the customer id comes from the stored session, never from the request.
No model is called. One failing get_order keeps its row with summary and item_name set to None.
"""

from __future__ import annotations

from typing import Any

from services.agent.api.deps import AppState
from services.agent.api.evidence import MAX_ITEM_NAME_CHARS, item_summary
from services.agent.api.schemas import OrderRowOut
from services.agent.session import Session
from services.agent.tools.read_tools import ReadTools, ToolContext
from services.agent.tools.results import LlmCallRecord, ToolCallRecord, ToolStatus, TurnSummary


class OrdersUnavailable(Exception):
    """The order list itself could not be read (Commerce down or failing)."""


class _NoPolicy:
    """The list never searches policy; this stands in for the retriever."""

    def search(self, query: str, k: int = 4, mode: str = "vector") -> list[Any]:
        """Always empty."""
        return []


class _NullRecorder:
    """Keeps nothing: a list view is not a chat turn and writes no records."""

    def record(self, record: ToolCallRecord) -> None:
        """Ignore a tool call record."""

    def record_llm(self, record: LlmCallRecord) -> None:
        """Ignore an LLM call record."""

    def record_turn(self, summary: TurnSummary) -> None:
        """Ignore a turn summary."""


def first_item_name(items: object) -> str | None:
    """The first item's name (capped), or None if there is none."""
    if not isinstance(items, list):
        return None
    for item in items:
        if isinstance(item, dict) and str(item.get("name") or "").strip():
            name = str(item["name"]).strip()
            if len(name) > MAX_ITEM_NAME_CHARS:
                name = name[: MAX_ITEM_NAME_CHARS - 1].rstrip() + "…"
            return name
    return None


def build_order_rows(tools: ReadTools) -> list[OrderRowOut]:
    """Up to 10 rows, newest first. Raises OrdersUnavailable if the list itself fails."""
    listing = tools.list_my_orders()
    if listing.record.status != ToolStatus.OK:
        raise OrdersUnavailable
    rows: list[OrderRowOut] = []
    for entry in listing.view.get("orders", []):
        detail = tools.get_order(str(entry.get("order_id")))
        items = detail.view.get("items") if detail.record.status == ToolStatus.OK else None
        rows.append(
            OrderRowOut(
                order_id=str(entry.get("order_id")),
                status=str(entry.get("status")),
                placed_on=str(entry.get("placed_on")),
                total=str(entry.get("total")),
                summary=item_summary(items),
                item_name=first_item_name(items),
            )
        )
    return rows


def load_order_rows(state: AppState, session: Session) -> list[OrderRowOut]:
    """Build the rows for one session on a fresh Commerce client, which is always closed."""
    client = state.new_commerce_client()
    try:
        ctx = ToolContext(
            session=session,
            commerce=client,
            policy=_NoPolicy(),
            now=state.clock(),
            recorder=_NullRecorder(),
        )
        return build_order_rows(ReadTools(ctx))
    finally:
        client.close()
