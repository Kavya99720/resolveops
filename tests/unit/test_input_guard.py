"""Tests for the input guard (clean and limit the customer's message before the graph)."""

from __future__ import annotations

from services.agent.graph.guard import (
    EMPTY_MESSAGE,
    MAX_USER_CHARS,
    TOO_LONG_MESSAGE,
    check_user_message,
)


def test_normal_message_is_unchanged() -> None:
    result = check_user_message("My order DM-10001 never arrived.")
    assert (result.ok, result.clean_text, result.reply) == (
        True,
        "My order DM-10001 never arrived.",
        None,
    )


def test_hindi_text_and_emoji_survive() -> None:
    text = "मेरा ऑर्डर नहीं आया 🙏"
    assert check_user_message(text).clean_text == text


def test_control_and_zero_width_characters_are_removed() -> None:
    result = check_user_message("re\x00fu\x07nd​ me‮ now﻿")
    assert result.ok and result.clean_text == "refund me now"


def test_newline_and_tab_are_kept_but_blank_runs_shrink() -> None:
    result = check_user_message("line one\n\n\n\n\nline\ttwo")
    assert result.clean_text == "line one\n\nline\ttwo"


def test_surrounding_space_is_trimmed() -> None:
    assert check_user_message("   hello  \n").clean_text == "hello"


def test_empty_or_only_invisible_text_gets_the_please_type_reply() -> None:
    for text in ("", "   ", "\x00​\n\t "):
        result = check_user_message(text)
        assert (result.ok, result.reply) == (False, EMPTY_MESSAGE)


def test_not_a_string_is_refused() -> None:
    for value in (None, 123, b"hi", ["hi"]):
        assert check_user_message(value).ok is False


def test_exactly_the_limit_is_accepted_and_one_more_is_refused() -> None:
    assert check_user_message("a" * MAX_USER_CHARS).ok is True
    result = check_user_message("a" * (MAX_USER_CHARS + 1))
    assert (result.ok, result.clean_text, result.reply) == (False, "", TOO_LONG_MESSAGE)


def test_the_limit_applies_after_cleaning() -> None:
    padded = "a" * MAX_USER_CHARS + "​" * 50  # invisible padding does not count
    assert check_user_message(padded).ok is True
