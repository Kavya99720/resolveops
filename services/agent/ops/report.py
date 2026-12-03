"""LLM Ops report: numbers per provider + model, worked out in Python from stored rows.

Plain SQLAlchemy selects only (no Postgres-only SQL). Everything printed is a number or a name
that passed the same pattern the writer uses, so no free text can appear.

Definitions (also printed under the table):
- calls: provider attempts for that provider + model (one row = one attempt).
- error rate: attempts whose status is not "ok", divided by calls.
- logical calls: attempts with route_index 0 (the first provider tried for a model call).
- fallback attempts: attempts with route_index above 0. Fallback rate = fallback attempts of that
  provider + model divided by ALL logical calls, so the rows add up to the overall rate.
- latency percentiles: nearest-rank, over successful attempts only, with the sample count n.
- tokens: sums, ignoring rows where the provider gave none. Cost comes from the price file.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from services.agent.db.models import LlmCallRow, TurnRow
from services.agent.ops.prices import Price, cost_paise

# The same pattern the writer uses for provider and model names (rows._NAME).
_NAME = re.compile(r"^[A-Za-z0-9_.:/-]{1,100}$")
UNKNOWN = "unknown"
OK_STATUS = "ok"


@dataclass(frozen=True)
class CallRow:
    """The columns of one llm_calls row that the report needs."""

    provider: str | None
    model: str | None
    status: str
    route_index: int
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True)
class TurnData:
    """The columns of one turns row that the report needs."""

    ended_reason: str | None
    llm_calls: int
    promise_replaced: bool


@dataclass(frozen=True)
class ModelStats:
    """The numbers for one provider + model."""

    name: str  # "provider/model"
    calls: int
    errors: int
    fallback_attempts: int
    ok_samples: int
    p50_ms: int | None
    p95_ms: int | None
    input_tokens: int
    output_tokens: int
    cost_paise: int


@dataclass(frozen=True)
class TurnTotals:
    """Per-turn totals."""

    turns: int
    avg_llm_calls: float
    step_cap_hits: int
    llm_cap_hits: int
    promise_replaced: int


@dataclass(frozen=True)
class Report:
    """Everything the text report prints."""

    models: tuple[ModelStats, ...]
    logical_calls: int
    turns: TurnTotals | None


def percentile(values: list[int], pct: int) -> int | None:
    """Nearest-rank percentile (0 < pct <= 100). None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(pct / 100 * len(ordered))
    return ordered[max(rank, 1) - 1]


def _label(provider: str | None, model: str | None) -> str:
    """provider/model, with anything that does not look like a name shown as "unknown"."""
    safe = [p if p and _NAME.match(p) else UNKNOWN for p in (provider, model)]
    return f"{safe[0]}/{safe[1]}"


def _model_stats(name: str, rows: list[CallRow], price: Price | None) -> ModelStats:
    ok_latencies = [r.latency_ms for r in rows if r.status == OK_STATUS]
    input_tokens = sum(r.input_tokens for r in rows if r.input_tokens is not None)
    output_tokens = sum(r.output_tokens for r in rows if r.output_tokens is not None)
    return ModelStats(
        name=name,
        calls=len(rows),
        errors=sum(1 for r in rows if r.status != OK_STATUS),
        fallback_attempts=sum(1 for r in rows if r.route_index > 0),
        ok_samples=len(ok_latencies),
        p50_ms=percentile(ok_latencies, 50),
        p95_ms=percentile(ok_latencies, 95),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_paise=cost_paise(price, input_tokens, output_tokens),
    )


def _turn_totals(turns: list[TurnData]) -> TurnTotals | None:
    if not turns:
        return None
    return TurnTotals(
        turns=len(turns),
        avg_llm_calls=sum(t.llm_calls for t in turns) / len(turns),
        step_cap_hits=sum(1 for t in turns if t.ended_reason == "step_cap"),
        llm_cap_hits=sum(1 for t in turns if t.ended_reason == "llm_cap"),
        promise_replaced=sum(1 for t in turns if t.promise_replaced),
    )


def build_report(
    calls: Iterable[CallRow], turns: Iterable[TurnData], prices: Mapping[str, Price]
) -> Report:
    """Group the rows by provider + model and work out every number."""
    groups: dict[str, list[CallRow]] = defaultdict(list)
    logical = 0
    for call in calls:
        groups[_label(call.provider, call.model)].append(call)
        logical += 1 if call.route_index == 0 else 0
    models = tuple(
        _model_stats(name, rows, prices.get(name)) for name, rows in sorted(groups.items())
    )
    return Report(models=models, logical_calls=logical, turns=_turn_totals(list(turns)))


# ---------- reading rows ----------


def load_rows(
    session: Session, since: datetime | None = None, session_id: str | None = None
) -> tuple[list[CallRow], list[TurnData]]:
    """Read the rows the report needs (read-only; optional filters on started_at and session)."""
    call_query = select(
        LlmCallRow.provider,
        LlmCallRow.model,
        LlmCallRow.status,
        LlmCallRow.route_index,
        LlmCallRow.latency_ms,
        LlmCallRow.input_tokens,
        LlmCallRow.output_tokens,
    )
    turn_query = select(TurnRow.ended_reason, TurnRow.llm_calls, TurnRow.promise_replaced)
    if since is not None:
        call_query = call_query.where(LlmCallRow.started_at >= since)
        turn_query = turn_query.where(TurnRow.started_at >= since)
    if session_id is not None:
        call_query = call_query.where(LlmCallRow.session_id == session_id)
        turn_query = turn_query.where(TurnRow.session_id == session_id)
    calls = [CallRow(*row) for row in session.execute(call_query)]
    turns = [TurnData(*row) for row in session.execute(turn_query)]
    return calls, turns


# ---------- text ----------


def _pct(part: int, whole: int) -> str:
    return "-" if whole == 0 else f"{part * 100 / whole:.1f}%"


def _ms(value: int | None) -> str:
    return "-" if value is None else str(value)


def format_report(report: Report) -> str:
    """The plain text report. An empty report says so in one clear line."""
    if not report.models and report.turns is None:
        return "No data: no LLM calls or turns are recorded for this filter."
    lines: list[str] = []
    if report.models:
        header = (
            f"{'provider/model':<40} {'calls':>6} {'err%':>6} {'fb':>4} {'fb%':>6} "
            f"{'p50ms':>7} {'p95ms':>7} {'n':>5} {'in_tok':>9} {'out_tok':>9} {'cost_paise':>10}"
        )
        lines += [header, "-" * len(header)]
        for m in report.models:
            lines.append(
                f"{m.name[:40]:<40} {m.calls:>6} {_pct(m.errors, m.calls):>6} "
                f"{m.fallback_attempts:>4} {_pct(m.fallback_attempts, report.logical_calls):>6} "
                f"{_ms(m.p50_ms):>7} {_ms(m.p95_ms):>7} {m.ok_samples:>5} "
                f"{m.input_tokens:>9} {m.output_tokens:>9} {m.cost_paise:>10}"
            )
        total_fb = sum(m.fallback_attempts for m in report.models)
        lines += [
            "",
            f"logical calls: {report.logical_calls}   fallback attempts: {total_fb}   "
            f"overall fallback rate: {_pct(total_fb, report.logical_calls)}",
            "err% = attempts not ok / calls. fb = attempts after the first provider; "
            "fb% = fb / all logical calls.",
            "p50/p95 = nearest-rank over successful attempts only; n = how many. "
            "Tokens ignore missing values. Cost in paise from the price file (missing = 0).",
        ]
    else:
        lines.append("LLM calls: no data.")
    totals = report.turns
    lines.append("")
    if totals is None:
        lines.append("Turns: no data.")
    else:
        lines.append(
            f"turns: {totals.turns}   avg llm calls per turn: {totals.avg_llm_calls:.2f}   "
            f"step_cap hits: {totals.step_cap_hits}   llm_cap hits: {totals.llm_cap_hits}   "
            f"promise_replaced: {totals.promise_replaced}"
        )
    return "\n".join(lines)
