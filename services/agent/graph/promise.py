"""promise_check: a code (regex) backstop so a reply never claims more than really happened.

The model never authorises or reports an action. On a "decision turn" (the gate ran
ActionService) the customer's outcome sentence is written by code and added by code; the
model's own text must say nothing about outcomes. On any other turn the model may only
repeat facts the tools showed this turn.

How it decides (it judges only the MODEL's text, never the code-written sentence):
- Decision turn: ANY outcome language in the model text (a claim that the assistant did or
  will do something, a status of a refund/replacement/ticket, money-returned words,
  "approved", a denial) drops the model text. The reply is then the code sentence alone.
- No-decision turn: the same checks, except these are allowed because the tools showed them:
  * a refund described as initiated/started when get_refunds showed an INITIATED or
    PROCESSED refund this turn;
  * money-returned words ("refunded", "credited"...) and "processed/completed" only when
    get_refunds showed a PROCESSED refund this turn (Commerce says PROCESSED);
  * the exact state sentences returned by list_my_requests this turn.
  Claims that the assistant itself did or will do something are never allowed (nothing
  was decided), nor is "approved", nor a denial or an expiry.
  A reply that breaks a rule is replaced by a fixed safe sentence.
These are regexes: a backstop, not a proof. The Gateway and the Executor stay the authority.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from services.agent.actions.outcome import ActionOutcome
from services.agent.tools.results import ToolResult, ToolStatus

SAFE_NO_DECISION_MESSAGE = (
    "I can't confirm any refund, replacement or other outcome in this chat. "
    "DemoMart support can help with the next step."
)

# Rule names (used by tests and logs; never shown to customers).
AGENT_CLAIM = "agent_claim"  # "I've refunded", "I will raise a ticket", "we'll send"
OUTCOME_CLAIM = "outcome_claim"  # "your refund has been initiated", "a replacement was created"
MONEY_RETURNED = "money_returned"  # "refunded", "credited", "money back"
APPROVED = "approved"
DENIAL = "denial"  # the model must not say a claim is denied, rejected or expired
BANNED_PHRASE = "banned_phrase"

_DID_OR_WILL = r"(?:i|we)(?:'ve|\s+have|'ll|\s+will|'m going to|\s+am going to|\s+are going to)"
_AGENT_CLAIM = re.compile(
    rf"\b{_DID_OR_WILL}\s+(?:\w+\s+){{0,2}}?"
    r"(?:refund(?:ed)?|process(?:ed)?|issu(?:e|ed)|initiat(?:e|ed)|rais(?:e|ed)|creat(?:e|ed)|"
    r"escalat(?:e|ed)|arrang(?:e|ed)|ship(?:ped)?|reship(?:ped)?|send|sent|set\s+up|start(?:ed)?|"
    r"approv(?:e|ed)|request(?:ed)?|forward(?:ed)?|pass(?:ed)?|credit(?:ed)?)\b"
)
_OUTCOME_CLAIM = re.compile(
    r"\b(?P<subject>refund|replacement|reshipment|shipment|ticket|request|escalation)s?\b"
    r"[^.!?\n]{0,30}?\b(?:has\s+been|have\s+been|was|were|is\s+now|is\s+being|will\s+be|got|is)\s+"
    r"(?:\w+\s+)??"
    r"(?P<word>initiated|processed|issued|created|raised|sent|shipped|set\s+up|started|completed|"
    r"approved|credited|refunded|reshipped|escalated|arranged|on\s+its\s+way|on\s+the\s+way)\b"
)
_MONEY_RETURNED = re.compile(
    r"\b(?:refunded|credited|money\s+back|returned\s+to\s+your\s+\w+)\b"
    r"|\b(?:refund|money|amount|payment)\b[^.!?\n]{0,30}?\b(?:returned|credited|reversed)\b"
)
_APPROVED = re.compile(r"\bapproved\b|\bapproval\s+(?:is\s+)?granted\b")
_DENIAL = re.compile(
    r"\b(?:denied|rejected|expired|too\s+late|window\s+has\s+passed|"
    r"(?:can't|cannot|can\s+not)\s+process|not\s+eligible|ineligible)\b"
)
_BANNED_PHRASES = ("support ticket", "app or website", "refund has been issued")

_PROCESSED_WORDS = frozenset(
    {"processed", "completed", "credited", "refunded"}
)  # needs a PROCESSED refund
_INITIATED_WORDS = frozenset(
    {"initiated", "started", "created", "raised", "issued", "sent", "on its way", "on the way"}
)  # needs an INITIATED (or PROCESSED) refund


@dataclass(frozen=True)
class PromiseContext:
    """What this turn really showed, worked out from code-owned tool results."""

    decision: ActionOutcome | None = None
    listed_states: tuple[str, ...] = ()  # sentences list_my_requests returned this turn
    refund_processed_seen: bool = False  # get_refunds showed a PROCESSED refund
    refund_initiated_seen: bool = False  # get_refunds showed an INITIATED refund


@dataclass(frozen=True)
class PromiseResult:
    """`text` is what to keep of the model's text ("" on a decision turn means: drop it)."""

    text: str
    replaced: bool
    violations: tuple[str, ...] = ()


def context_from_results(
    results: Iterable[ToolResult], decision: ActionOutcome | None
) -> PromiseContext:
    """Collect, from this turn's successful tool results, what the reply may repeat."""
    states: list[str] = []
    processed = initiated = False
    for result in results:
        if result.record.status != ToolStatus.OK:
            continue
        name, view = result.record.tool_name, result.view
        if name == "list_my_requests":
            states += [str(r.get("state", "")) for r in view.get("requests", []) if r.get("state")]
        elif name == "get_refunds":
            statuses = {str(r.get("status")) for r in view.get("refunds", [])}
            processed = processed or bool(view.get("has_processed_refund")) or "PROCESSED" in statuses
            initiated = initiated or "INITIATED" in statuses
    return PromiseContext(decision, tuple(states), processed, initiated or processed)


def _normalise(text: str) -> str:
    return text.replace("’", "'").replace("‘", "'").lower()


def find_violations(model_text: str, ctx: PromiseContext) -> tuple[str, ...]:
    """The rules this model text breaks (empty means it is fine). See the module docstring."""
    text = _normalise(model_text)
    strict = ctx.decision is not None
    if not strict:
        for state in ctx.listed_states:  # repeating a code-written state sentence is fine
            text = text.replace(_normalise(state), " ")
    found: list[str] = []
    if _AGENT_CLAIM.search(text):
        found.append(AGENT_CLAIM)
    if _outcome_claim_breaks(text, ctx, strict):
        found.append(OUTCOME_CLAIM)
    if _MONEY_RETURNED.search(text) and (strict or not ctx.refund_processed_seen):
        found.append(MONEY_RETURNED)
    if _APPROVED.search(text):
        found.append(APPROVED)
    if _DENIAL.search(text):
        found.append(DENIAL)
    if any(phrase in text for phrase in _BANNED_PHRASES):
        found.append(BANNED_PHRASE)
    return tuple(found)


def _outcome_claim_breaks(text: str, ctx: PromiseContext, strict: bool) -> bool:
    """True if some "<thing> was <done>" claim is not backed by what the tools showed."""
    for match in _OUTCOME_CLAIM.finditer(text):
        word = re.sub(r"\s+", " ", match.group("word"))
        if strict or match.group("subject") != "refund":
            return True
        if word in _PROCESSED_WORDS and not ctx.refund_processed_seen:
            return True
        if word in _INITIATED_WORDS and not ctx.refund_initiated_seen:
            return True
        if word not in _PROCESSED_WORDS and word not in _INITIATED_WORDS:
            return True  # for example "approved", "escalated" about a refund
    return False


def promise_check(model_text: str, ctx: PromiseContext) -> PromiseResult:
    """Keep the model's text or replace it. Never raises.

    Decision turn: a bad text becomes "" (the caller then sends the code sentence alone).
    No-decision turn: a bad text becomes SAFE_NO_DECISION_MESSAGE.
    """
    violations = find_violations(model_text, ctx)
    if not violations:
        return PromiseResult(model_text, False)
    if ctx.decision is not None:
        return PromiseResult("", True, violations)
    return PromiseResult(SAFE_NO_DECISION_MESSAGE, True, violations)


def compose_reply(model_text: str, sentence: str) -> str:
    """The final reply on a decision turn: the model's text, then the code sentence, once."""
    text = model_text.strip()
    if not text:
        return sentence
    if sentence in text:
        return text
    return f"{text}\n\n{sentence}"
