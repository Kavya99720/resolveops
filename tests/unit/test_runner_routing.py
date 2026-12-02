"""M7-0 task 4: the runner fills the provider fields of the turn summary, and the startup
code builds a plain client for one provider and a routed client for two.

Fakes only: no network, no .env, no real keys. The settings objects are built by hand.
"""

from __future__ import annotations

import inspect
from datetime import UTC, datetime

import httpx
from fakes import FakeSearcher
from test_agent_graph import BASE_URL, COMMERCE_KEY, SESSION, make_agent
from test_llm_router import gemini_spec, groq_spec, http_error, make_router, ok, route_settings

from services.agent.api import deps
from services.agent.graph.runner import AgentRunner, ConversationStore
from services.agent.llm.groq_client import LlmClient
from services.agent.llm.router import RoutedLlmClient, build_llm_client
from services.agent.settings import AgentSettings
from services.agent.tools.commerce_client import CommerceClient
from services.agent.tools.read_tools import TOOL_SPECS
from services.agent.tools.results import ListRecorder

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


def _commerce_client() -> CommerceClient:
    """A Commerce client that answers 404 to everything (these turns call no tool)."""
    transport = httpx.MockTransport(lambda request: httpx.Response(404, json={"detail": "x"}))
    return CommerceClient(
        AgentSettings(BASE_URL, COMMERCE_KEY, read_retries=0), transport=transport, sleep=lambda _s: None
    )


def test_a_plain_client_leaves_the_provider_fields_at_their_defaults() -> None:
    agent = make_agent(fallback=ok("plain answer"))
    result = agent.runner.run_turn(SESSION, "Where is my order DM-10001?")
    summary = result.summary
    assert summary.llm_calls >= 1
    assert summary.provider_attempts == 0
    assert summary.fallbacks == 0
    assert summary.final_provider is None
    assert summary.final_model is None
    assert agent.recorder.turn_records[-1] == summary


def test_a_routed_turn_fills_the_provider_fields() -> None:
    # groq fails once and its breaker opens at once, so every later call goes straight to gemini.
    router = make_router(
        {"groq": [http_error(500)], "gemini": [ok("from gemini")] * 8},
        breaker_failures=1,
    )
    runner = AgentRunner(
        router.client,
        FakeSearcher(),
        _commerce_client,
        router.recorder,
        ConversationStore(),
        now=lambda: NOW,
        new_turn_id=lambda: "turn-1",
    )
    result = runner.run_turn(SESSION, "Where is my order DM-10001?")
    summary = result.summary
    assert summary.llm_calls >= 1
    assert summary.fallbacks == 1  # one later provider tried after groq failed
    assert summary.provider_attempts == summary.llm_calls + 1  # one extra attempt, the groq failure
    assert summary.final_provider == "gemini"
    assert summary.final_model == "gemini-model"
    assert router.recorder.turn_records[-1] == summary
    assert [r.provider for r in router.recorder.llm_records][:2] == ["groq", "gemini"]


def test_one_groq_provider_builds_a_plain_client() -> None:
    client = build_llm_client(route_settings(groq_spec()), TOOL_SPECS)  # builds ChatGroq; no request
    assert type(client) is LlmClient
    assert not hasattr(client.for_turn("s", ListRecorder()), "provider_attempts")


def test_groq_plus_gemini_builds_a_routed_client() -> None:
    client = build_llm_client(route_settings(groq_spec(), gemini_spec()), TOOL_SPECS, now=lambda: NOW)
    assert isinstance(client, RoutedLlmClient)
    turn = client.for_turn("s", ListRecorder())
    assert (turn.provider_attempts, turn.fallbacks, turn.final_provider) == (0, 0, None)


def test_the_api_startup_code_builds_its_client_with_build_llm_client() -> None:
    source = inspect.getsource(deps.build_real_state)
    assert "build_llm_client" in source and "build_groq_client" not in source
