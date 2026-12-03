"""Tests for the price loader, the report maths and text, and the report script. No Postgres."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from scripts.llm_ops_report import main as report_main
from scripts.llm_ops_report import parse_since
from services.agent.db.base import Base
from services.agent.db.models import LlmCallRow, TurnRow
from services.agent.ops.prices import (
    Price,
    PriceFileError,
    cost_paise,
    load_prices,
    parse_prices,
)
from services.agent.ops.report import (
    CallRow,
    TurnData,
    build_report,
    format_report,
    load_rows,
    percentile,
)


def call(
    provider: str | None = "groq",
    model: str | None = "m1",
    status: str = "ok",
    route_index: int = 0,
    latency_ms: int = 100,
    input_tokens: int | None = 10,
    output_tokens: int | None = 5,
) -> CallRow:
    return CallRow(provider, model, status, route_index, latency_ms, input_tokens, output_tokens)


# ---------- percentile maths ----------


@pytest.mark.parametrize(
    ("values", "pct", "expected"),
    [
        (list(range(1, 11)), 50, 5),
        (list(range(1, 11)), 95, 10),
        (list(range(1, 101)), 95, 95),
        ([7], 50, 7),
        ([7], 95, 7),
        ([30, 10, 20], 50, 20),  # unsorted input
        ([1, 2, 3, 4], 100, 4),
        ([], 50, None),
    ],
)
def test_percentile_nearest_rank(values: list[int], pct: int, expected: int | None) -> None:
    assert percentile(values, pct) == expected


# ---------- report numbers ----------


def test_fallback_rate_is_attempts_after_the_first_over_logical_calls() -> None:
    rows = [
        call(status="rate_limited", route_index=0),  # logical call 1 failed on groq...
        call("gemini", "g1", route_index=1),  # ...and was answered by gemini (a fallback)
        call(route_index=0),  # logical call 2
        call(route_index=0),  # logical call 3
        call(route_index=0),  # logical call 4
    ]
    report = build_report(rows, [], {})
    assert report.logical_calls == 4
    by_name = {m.name: m for m in report.models}
    assert by_name["groq/m1"].fallback_attempts == 0
    assert by_name["gemini/g1"].fallback_attempts == 1
    text = format_report(report)
    assert "overall fallback rate: 25.0%" in text


def test_error_rate_and_latency_use_the_right_rows() -> None:
    rows = [
        call(latency_ms=100),
        call(latency_ms=200),
        call(latency_ms=300),
        call(latency_ms=5000, status="unavailable"),  # an error: counted, but not in latency
    ]
    stats = build_report(rows, [], {}).models[0]
    assert (stats.calls, stats.errors) == (4, 1)
    assert stats.ok_samples == 3
    assert (stats.p50_ms, stats.p95_ms) == (200, 300)


def test_null_tokens_are_ignored() -> None:
    rows = [
        call(input_tokens=100, output_tokens=None),
        call(input_tokens=None, output_tokens=40),
        call(input_tokens=50, output_tokens=10),
    ]
    stats = build_report(rows, [], {}).models[0]
    assert (stats.input_tokens, stats.output_tokens) == (150, 50)


def test_rows_are_grouped_by_provider_and_model() -> None:
    rows = [call("groq", "a"), call("groq", "b"), call("gemini", "a"), call("groq", "a")]
    counts = {m.name: m.calls for m in build_report(rows, [], {}).models}
    assert counts == {"groq/a": 2, "groq/b": 1, "gemini/a": 1}


def test_cost_comes_from_prices_and_missing_entry_means_zero() -> None:
    rows = [
        call("groq", "m1", input_tokens=2_000_000, output_tokens=500_000),
        call("gemini", "g1", input_tokens=2_000_000, output_tokens=500_000),
    ]
    prices = {"groq/m1": Price(input_per_1m_paise=150, output_per_1m_paise=600)}
    costs = {m.name: m.cost_paise for m in build_report(rows, [], prices).models}
    assert costs == {"groq/m1": 2 * 150 + 600 // 2, "gemini/g1": 0}


def test_cost_rounds_down_to_whole_paise() -> None:
    assert cost_paise(Price(1, 0), 999_999, 0) == 0
    assert cost_paise(Price(1, 0), 1_000_000, 0) == 1
    assert cost_paise(None, 10**9, 10**9) == 0


def test_turn_totals() -> None:
    turns = [
        TurnData("answered", 2, False),
        TurnData("step_cap", 4, True),
        TurnData("llm_cap", 6, False),
        TurnData("answered", 4, True),
    ]
    totals = build_report([], turns, {}).turns
    assert totals is not None
    assert (totals.turns, totals.avg_llm_calls) == (4, 4.0)
    assert (totals.step_cap_hits, totals.llm_cap_hits, totals.promise_replaced) == (1, 1, 2)


# ---------- text ----------


def test_report_text_shows_sample_count_next_to_percentiles() -> None:
    text = format_report(build_report([call(latency_ms=120), call(latency_ms=480)], [], {}))
    header = next(line for line in text.splitlines() if line.startswith("provider/model"))
    assert header.index("p50ms") < header.index("p95ms") < header.index(" n ")
    row = next(line for line in text.splitlines() if line.startswith("groq/m1"))
    assert row.split()[5:8] == ["120", "480", "2"]  # p50, p95, n


def test_empty_report_says_no_data() -> None:
    text = format_report(build_report([], [], {}))
    assert text.startswith("No data")
    assert "\n" not in text


def test_calls_without_turns_and_turns_without_calls_do_not_crash() -> None:
    assert "Turns: no data." in format_report(build_report([call()], [], {}))
    assert "LLM calls: no data." in format_report(build_report([], [TurnData("answered", 1, False)], {}))


def test_names_that_do_not_look_like_names_are_not_printed() -> None:
    secret = "gsk_SECRET with spaces"
    text = format_report(build_report([call(provider=secret, model=None)], [], {}))
    assert "SECRET" not in text
    assert "unknown/unknown" in text


# ---------- price loader ----------


def _write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "prices.json"
    path.write_text(content, encoding="utf-8")
    return path


def test_good_price_file_loads(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        json.dumps({"groq/llama-3.3-70b": {"input_per_1m_paise": 5, "output_per_1m_paise": 9}}),
    )
    assert load_prices(path) == {"groq/llama-3.3-70b": Price(5, 9)}


def test_example_file_in_the_repo_is_valid() -> None:
    example = Path(__file__).resolve().parents[2] / "config" / "llm_prices.example.json"
    assert load_prices(example)  # not empty, and parses without error


def test_missing_file_or_no_path_means_no_prices(tmp_path: Path) -> None:
    assert load_prices(tmp_path / "nope.json") == {}
    assert load_prices(None) == {}


@pytest.mark.parametrize(
    ("data", "field"),
    [
        ([], "JSON object"),
        ({"nomodel": {}}, "provider/model"),
        ({"groq/": {}}, "provider/model"),
        ({"groq/m": "free"}, '"groq/m"'),
        ({"groq/m": {"input_per_1m_paise": 1}}, "groq/m.output_per_1m_paise"),
        (
            {"groq/m": {"input_per_1m_paise": 1, "output_per_1m_paise": 1, "extra": 1}},
            'unknown field "extra"',
        ),
        ({"groq/m": {"input_per_1m_paise": -1, "output_per_1m_paise": 1}}, "groq/m.input_per_1m_paise"),
        ({"groq/m": {"input_per_1m_paise": 1.5, "output_per_1m_paise": 1}}, "groq/m.input_per_1m_paise"),
        ({"groq/m": {"input_per_1m_paise": "1", "output_per_1m_paise": 1}}, "groq/m.input_per_1m_paise"),
        ({"groq/m": {"input_per_1m_paise": True, "output_per_1m_paise": 1}}, "groq/m.input_per_1m_paise"),
    ],
)
def test_bad_price_file_names_the_field(data: object, field: str) -> None:
    with pytest.raises(PriceFileError) as error:
        parse_prices(data)
    assert field in str(error.value)


def test_invalid_json_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(PriceFileError, match="not valid JSON"):
        load_prices(_write(tmp_path, "{not json"))


# ---------- reading rows (SQLite stands in for Postgres) ----------


def _engine():  # noqa: ANN202
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    ).execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(engine)
    return engine


def _llm_row(session_id: str, day: int) -> LlmCallRow:
    return LlmCallRow(
        session_id=session_id,
        provider="groq",
        model="m1",
        route_index=0,
        status="ok",
        attempts=1,
        latency_ms=100,
        input_tokens=None,
        output_tokens=3,
        started_at=datetime(2026, 12, day, 12, 0, tzinfo=UTC),
    )


def _turn_row(session_id: str, day: int) -> TurnRow:
    return TurnRow(
        session_id=session_id,
        ended_reason="answered",
        llm_calls=1,
        tool_steps=0,
        tool_calls=0,
        latency_ms=10,
        started_at=datetime(2026, 12, day, 12, 0, tzinfo=UTC),
        promise_replaced=False,
        decision_made=False,
        provider_attempts=1,
        fallbacks=0,
    )


def test_load_rows_filters_by_since_and_session() -> None:
    engine = _engine()
    with Session(engine) as db:
        db.add_all([_llm_row("a", 1), _llm_row("a", 5), _llm_row("b", 5)])
        db.add_all([_turn_row("a", 1), _turn_row("b", 5)])
        db.commit()
        everything = load_rows(db)
        since = load_rows(db, since=datetime(2026, 12, 3, tzinfo=UTC))
        one_session = load_rows(db, session_id="a")
    assert (len(everything[0]), len(everything[1])) == (3, 2)
    assert (len(since[0]), len(since[1])) == (2, 1)
    assert (len(one_session[0]), len(one_session[1])) == (2, 1)
    assert everything[0][0].input_tokens is None  # a null stays None


# ---------- the script ----------


def test_script_refuses_without_database_url(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert report_main([]) == 1
    assert "REFUSED" in capsys.readouterr().out


def test_script_stops_on_a_bad_price_file_before_touching_the_database(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    bad = _write(tmp_path, json.dumps({"groq/m": {"input_per_1m_paise": -5, "output_per_1m_paise": 0}}))
    assert report_main(["--prices", str(bad)]) == 2
    assert "groq/m.input_per_1m_paise" in capsys.readouterr().out


def test_parse_since() -> None:
    assert parse_since("2026-12-01") == datetime(2026, 12, 1, tzinfo=UTC)
    assert parse_since("2026-12-01T09:30+00:00") == datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
    with pytest.raises(Exception):  # noqa: B017, PT011 - argparse.ArgumentTypeError
        parse_since("yesterday")
