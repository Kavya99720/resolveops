"""Tests for the agent clock. It must agree with the Commerce clock."""

from __future__ import annotations

from services.agent import clock as agent_clock
from services.commerce.app import clock as commerce_clock


def test_agent_now_constant_equals_commerce_now_constant():
    assert agent_clock.NOW == commerce_clock.NOW


def test_now_is_the_fixed_time_by_default(monkeypatch):
    monkeypatch.delenv("USE_REAL_CLOCK", raising=False)
    assert agent_clock.now() == agent_clock.NOW


def test_real_clock_switch_gives_a_different_time(monkeypatch):
    monkeypatch.setenv("USE_REAL_CLOCK", "1")
    assert agent_clock.now() != agent_clock.NOW


def test_now_is_timezone_aware():
    assert agent_clock.NOW.tzinfo is not None
