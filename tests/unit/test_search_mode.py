"""Unit tests for the POLICY_SEARCH_MODE setting."""

from __future__ import annotations

import pytest

from services.agent.rag.search_mode import DEFAULT_SEARCH_MODE, SEARCH_MODES, search_mode_from_env


def test_default_is_vector() -> None:
    assert DEFAULT_SEARCH_MODE == "vector"


def test_unset_gives_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POLICY_SEARCH_MODE", raising=False)
    assert search_mode_from_env() == "vector"


@pytest.mark.parametrize("mode", SEARCH_MODES)
def test_each_valid_mode_is_accepted(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setenv("POLICY_SEARCH_MODE", mode)
    assert search_mode_from_env() == mode


@pytest.mark.parametrize("value", ["", "  ", "semantic", "rerank"])
def test_empty_or_unknown_gives_default(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("POLICY_SEARCH_MODE", value)
    assert search_mode_from_env() == "vector"


def test_case_and_spaces_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLICY_SEARCH_MODE", "  BM25 ")
    assert search_mode_from_env() == "bm25"
