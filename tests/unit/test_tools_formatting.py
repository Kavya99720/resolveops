"""Unit tests for the tools formatting helpers (pure functions)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from services.agent.tools.formatting import (
    clean_text,
    format_date,
    format_datetime_utc,
    format_rupees,
    normalize_order_id,
)

IST = timezone(timedelta(hours=5, minutes=30))


class TestFormatRupees:
    """format_rupees(): integer paise -> rupee text with Indian grouping."""

    @pytest.mark.parametrize(
        ("paise", "expected"),
        [
            (0, "Rs 0"),
            (100, "Rs 1"),
            (150, "Rs 1.50"),
            (5, "Rs 0.05"),
            (99900, "Rs 999"),
            (149900, "Rs 1,499"),
            (899900, "Rs 8,999"),
            (9999900, "Rs 99,999"),
        ],
    )
    def test_small_amounts(self, paise, expected):
        assert format_rupees(paise) == expected

    @pytest.mark.parametrize(
        ("paise", "expected"),
        [
            (10000000, "Rs 1,00,000"),  # one lakh
            (15000000, "Rs 1,50,000"),
            (123456700, "Rs 12,34,567"),
            (15000050, "Rs 1,50,000.50"),
        ],
    )
    def test_lakh_amounts(self, paise, expected):
        assert format_rupees(paise) == expected

    @pytest.mark.parametrize(
        ("paise", "expected"),
        [
            (1000000000, "Rs 1,00,00,000"),  # one crore
            (12345678900, "Rs 12,34,56,789"),
            (1000000050, "Rs 1,00,00,000.50"),
        ],
    )
    def test_crore_amounts(self, paise, expected):
        assert format_rupees(paise) == expected

    def test_negative_amount_keeps_the_sign(self):
        assert format_rupees(-149900) == "-Rs 1,499"

    @pytest.mark.parametrize("bad", [True, 1499.0, "149900", None])
    def test_non_int_raises(self, bad):
        with pytest.raises(TypeError):
            format_rupees(bad)


class TestDates:
    """format_date() and format_datetime_utc() always show UTC."""

    def test_date(self):
        assert format_date(datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)) == "2026-11-20"

    def test_datetime_converts_to_utc(self):
        local = datetime(2026, 11, 20, 17, 30, tzinfo=IST)
        assert format_datetime_utc(local) == "2026-11-20 12:00 UTC"

    def test_date_uses_the_utc_day(self):
        early_ist = datetime(2026, 11, 21, 2, 0, tzinfo=IST)  # still 20 Nov in UTC
        assert format_date(early_ist) == "2026-11-20"

    def test_naive_datetime_raises(self):
        with pytest.raises(ValueError):
            format_datetime_utc(datetime(2026, 11, 20, 12, 0))


class TestCleanText:
    """clean_text(): one line, no control characters, shortened."""

    def test_short_text_is_unchanged(self):
        assert clean_text("Left with neighbour", 50) == "Left with neighbour"

    def test_none_gives_empty_text(self):
        assert clean_text(None, 50) == ""

    def test_newlines_and_tabs_become_single_spaces(self):
        assert clean_text("a\n\nb\tc", 50) == "a b c"

    def test_control_characters_are_removed(self):
        assert clean_text("a\x00b\x1fc", 50) == "a b c"

    def test_long_text_is_cut_with_dots(self):
        assert clean_text("x" * 100, 20) == "x" * 17 + "..."

    def test_result_never_exceeds_the_limit(self):
        assert len(clean_text("word " * 100, 30)) <= 30

    def test_text_exactly_at_the_limit_is_kept(self):
        assert clean_text("x" * 20, 20) == "x" * 20


class TestNormalizeOrderId:
    """normalize_order_id(): a clean id, or None for anything else."""

    def test_valid_id_is_returned(self):
        assert normalize_order_id("DM-10001") == "DM-10001"

    def test_spaces_and_case_are_fixed(self):
        assert normalize_order_id("  dm-10001 ") == "DM-10001"

    def test_longest_allowed_id(self):
        order_id = "DM-" + "1" * 17  # 20 characters
        assert normalize_order_id(order_id) == order_id

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "DM-",
            "DM-abc",
            "XX-10001",
            "10001",
            "DM-10001; DROP TABLE orders",
            "DM-10001/payments",
            "../etc/passwd",
            "DM-" + "1" * 18,  # 21 characters: too long
            "DM-1000\n1",
        ],
    )
    def test_invalid_ids_give_none(self, bad):
        assert normalize_order_id(bad) is None

    @pytest.mark.parametrize("bad", [None, 10001, ["DM-10001"], {"id": "DM-10001"}])
    def test_non_string_gives_none(self, bad):
        assert normalize_order_id(bad) is None
