"""Unit tests for load_route_settings. Environment variables are faked; .env is never read."""

from __future__ import annotations

import pytest

from services.agent import settings as settings_module
from services.agent.settings import (
    DEFAULT_GEMINI_BASE_URL,
    ProviderSpec,
    RouteSettings,
    load_route_settings,
)

GROQ_KEY = "gsk_test_key_123"
GEMINI_KEY = "AIza_test_key_456"

_NAMES = (
    "GROQ_API_KEY",
    "GROQ_MODEL",
    "GROQ_REQUESTS_PER_MINUTE",
    "GROQ_REASONING_EFFORT",
    "GROQ_MAX_OUTPUT_TOKENS",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_BASE_URL",
    "GEMINI_REQUESTS_PER_MINUTE",
    "GEMINI_REASONING_EFFORT",
    "GEMINI_MAX_OUTPUT_TOKENS",
    "LLM_ROUTE_INVESTIGATE",
    "LLM_ROUTE_RESPOND",
    "LLM_BREAKER_FAILURES",
    "LLM_BREAKER_COOLDOWN_S",
    "LLM_MAX_PROVIDER_ATTEMPTS",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings_module, "load_dotenv", lambda *a, **k: False)
    for name in _NAMES:
        monkeypatch.delenv(name, raising=False)


def groq(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    monkeypatch.setenv("GROQ_MODEL", "groq-model")


def gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-model")


def names(settings: RouteSettings) -> tuple[str, ...]:
    return tuple(p.name for p in settings.providers)


def test_nothing_configured_is_not_an_error() -> None:
    settings = load_route_settings()
    assert settings.providers == ()
    assert settings.routes == {"investigate": (), "respond": ()}


def test_groq_only_matches_the_existing_groq_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    groq(monkeypatch)
    monkeypatch.setenv("GROQ_REQUESTS_PER_MINUTE", "30")
    settings = load_route_settings()
    (spec,) = settings.providers
    assert (spec.name, spec.model, spec.api_key) == ("groq", "groq-model", GROQ_KEY)
    assert spec.requests_per_minute == 30
    assert spec.reasoning_effort == "low"  # the same default as load_llm_settings
    assert spec.max_output_tokens == 1024
    assert settings.routes["investigate"] == settings.routes["respond"] == ("groq",)


def test_both_providers_default_route_is_groq_then_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    groq(monkeypatch)
    gemini(monkeypatch)
    settings = load_route_settings()
    assert names(settings) == ("groq", "gemini")
    assert settings.routes["investigate"] == ("groq", "gemini")
    assert settings.routes["respond"] == ("groq", "gemini")


def test_gemini_without_model_or_key_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    groq(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", GEMINI_KEY)  # no model: there is no default model
    assert names(load_route_settings()) == ("groq",)
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-model")  # no key
    assert names(load_route_settings()) == ("groq",)


def test_gemini_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    gemini(monkeypatch)
    (spec,) = load_route_settings().providers
    assert spec.base_url == DEFAULT_GEMINI_BASE_URL
    assert spec.reasoning_effort is None  # not sent unless configured
    monkeypatch.setenv("GEMINI_BASE_URL", "https://example.invalid/v1/")
    monkeypatch.setenv("GEMINI_REASONING_EFFORT", "Low")
    monkeypatch.setenv("GEMINI_REQUESTS_PER_MINUTE", "5")
    (spec,) = load_route_settings().providers
    assert spec.base_url == "https://example.invalid/v1/"
    assert spec.reasoning_effort == "low"
    assert spec.requests_per_minute == 5


def test_routes_can_be_set_per_step(monkeypatch: pytest.MonkeyPatch) -> None:
    groq(monkeypatch)
    gemini(monkeypatch)
    monkeypatch.setenv("LLM_ROUTE_INVESTIGATE", "gemini, groq")
    monkeypatch.setenv("LLM_ROUTE_RESPOND", "groq")
    routes = load_route_settings().routes
    assert routes == {"investigate": ("gemini", "groq"), "respond": ("groq",)}


def test_route_entries_that_are_not_configured_are_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    groq(monkeypatch)  # gemini has no key
    monkeypatch.setenv("LLM_ROUTE_INVESTIGATE", "gemini,groq,groq")
    assert load_route_settings().routes["investigate"] == ("groq",)


@pytest.mark.parametrize("bad", ["openai", "groq,,openai", ","])
def test_unknown_route_name_raises_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    groq(monkeypatch)
    monkeypatch.setenv("LLM_ROUTE_RESPOND", bad)
    with pytest.raises(RuntimeError) as info:
        load_route_settings()
    assert "openai" not in str(info.value)


def test_breaker_and_attempt_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_route_settings()
    assert (settings.breaker_failures, settings.breaker_cooldown_s) == (3, 60.0)
    assert settings.max_provider_attempts == 12
    monkeypatch.setenv("LLM_BREAKER_FAILURES", "5")
    monkeypatch.setenv("LLM_BREAKER_COOLDOWN_S", "12.5")
    monkeypatch.setenv("LLM_MAX_PROVIDER_ATTEMPTS", "20")
    settings = load_route_settings()
    assert (settings.breaker_failures, settings.breaker_cooldown_s) == (5, 12.5)
    assert settings.max_provider_attempts == 20


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("LLM_BREAKER_FAILURES", "0"),
        ("LLM_BREAKER_FAILURES", "abc"),
        ("LLM_MAX_PROVIDER_ATTEMPTS", "-1"),
        ("LLM_BREAKER_COOLDOWN_S", "0"),
        ("LLM_BREAKER_COOLDOWN_S", "-3"),
        ("LLM_BREAKER_COOLDOWN_S", "soon"),
        ("LLM_BREAKER_COOLDOWN_S", "nan"),
        ("GEMINI_REASONING_EFFORT", "extreme"),
        ("GEMINI_BASE_URL", "ftp://x"),
        ("GEMINI_REQUESTS_PER_MINUTE", "0"),
    ],
)
def test_bad_values_raise_without_echoing_them(
    monkeypatch: pytest.MonkeyPatch, name: str, bad: str
) -> None:
    gemini(monkeypatch)
    monkeypatch.setenv(name, bad)
    with pytest.raises(RuntimeError) as info:
        load_route_settings()
    assert bad not in str(info.value)


def test_keys_are_hidden_from_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    groq(monkeypatch)
    gemini(monkeypatch)
    settings = load_route_settings()
    text = repr(settings) + str(settings)
    assert GROQ_KEY not in text and GEMINI_KEY not in text
    assert "generativelanguage" not in text  # the URL is hidden too


def test_route_settings_reject_bad_limits() -> None:
    spec = ProviderSpec(name="groq", model="m", api_key="k")
    with pytest.raises(ValueError):
        RouteSettings(providers=(spec,), routes={}, breaker_failures=0)
    with pytest.raises(ValueError):
        RouteSettings(providers=(spec,), routes={}, breaker_cooldown_s=0)
    with pytest.raises(ValueError):
        RouteSettings(providers=(spec,), routes={}, max_provider_attempts=0)
