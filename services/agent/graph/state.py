"""The typed state of one agent turn."""

from __future__ import annotations

from enum import StrEnum
from typing import TypedDict

from langchain_core.messages import BaseMessage

from services.agent.actions.outcome import ActionOutcome
from services.agent.actions.proposals import ProposalInput
from services.agent.session import Session
from services.agent.tools.results import ToolResult


class EndedReason(StrEnum):
    """How a turn ended."""

    ANSWERED = "answered"  # normal answer from the respond step
    CLARIFY = "clarify"  # investigate asked one follow-up question, no tools ran
    STEP_CAP = "step_cap"  # tool-step cap reached
    LLM_CAP = "llm_cap"  # LLM-call cap or turn deadline reached
    LLM_DOWN = "llm_down"  # the model could not be reached (after retries) or failed


class AgentState(TypedDict):
    """Everything the graph passes between steps during one turn.

    Between turns only the user/assistant text and focus_order_id are kept (see
    ConversationStore); tool results and counters start fresh every turn.
    """

    messages: list[BaseMessage]  # history (user/assistant text) + this turn's working messages
    session: Session  # server-made; the model never sees or sets it
    focus_order_id: str | None  # the order we are talking about, validated DM-<digits>
    tool_results: list[ToolResult]  # this turn only
    tool_steps: int  # tool calls charged this turn
    llm_calls: int  # LLM calls made this turn
    final_reply: str | None  # set when the turn is finished
    ended_reason: EndedReason | None
    proposal: ProposalInput | None  # the one proposal accepted this turn (in memory only)
    outcome: ActionOutcome | None  # set by the gate node; makes this a "decision turn"
    model_text: str | None  # what the respond model wrote, before the code sentence is added
    promise_replaced: bool  # promise_check replaced the model's text this turn
