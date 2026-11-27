"""The exception-chain and frame helpers: class names and locations only, never the text."""

from __future__ import annotations

from types import SimpleNamespace

from scripts.gate_check import format_failure
from services.agent.error_info import (
    database_info,
    exception_chain,
    innermost_location,
    log_summary,
    root_cause,
    traceback_frames,
)

SECRET = "postgresql://user:pa55word@host/db SELECT secret FROM t WHERE k = 'gsk_KEY'"


class StoreError(Exception):
    """A custom error class (its module is this test module)."""


def _deep(level: int) -> None:
    if level == 0:
        raise KeyError(SECRET)
    _deep(level - 1)


def _chained() -> BaseException:
    try:
        try:
            _deep(2)
        except KeyError as cause:
            raise StoreError(SECRET) from cause
    except StoreError as error:
        return error
    raise AssertionError("unreachable")


def test_the_chain_lists_class_names_outermost_first_and_no_text() -> None:
    chain = exception_chain(_chained())
    assert chain == [f"{__name__}.StoreError", "KeyError"]
    assert SECRET not in " ".join(chain)


def test_an_implicit_context_is_followed_but_a_suppressed_one_is_not() -> None:
    try:
        try:
            raise KeyError("a")
        except KeyError:
            raise ValueError("b")  # noqa: B904 - on purpose: implicit context
    except ValueError as implicit:
        assert exception_chain(implicit) == ["ValueError", "KeyError"]
    try:
        try:
            raise KeyError("a")
        except KeyError:
            raise ValueError("b") from None
    except ValueError as suppressed:
        assert exception_chain(suppressed) == ["ValueError"]


def test_frames_are_file_line_function_innermost_last_and_limited() -> None:
    cause = root_cause(_chained())
    frames = traceback_frames(cause, limit=2)
    assert len(frames) == 2
    assert all(f.startswith("test_error_info.py:") for f in frames)
    assert frames[-1].endswith(" _deep") and frames[0].endswith(" _deep")
    assert len(traceback_frames(cause)) == 4  # _deep x3 plus _chained, at most 6 shown


def test_innermost_location_has_module_function_and_line() -> None:
    location = innermost_location(root_cause(_chained()))
    module, rest = location.split("._deep:")
    assert module == __name__ and rest.isdigit()
    assert innermost_location(KeyError("never raised")) == "unknown"


def test_nothing_secret_reaches_the_summary_or_the_failure_lines() -> None:
    error = _chained()
    text = log_summary(error) + "\n" + "\n".join(format_failure(error))
    for hidden in ("pa55word", "SELECT", "gsk_KEY", "postgresql://"):
        assert hidden not in text
    assert "StoreError" in text and "KeyError" in text and "root_at=" in text
    assert "frames of the root cause" in text


# ---------- database error identifiers ----------


class FakeDbError(Exception):
    """Shaped like a psycopg error: a .diag with identifier fields, and a message full of secrets."""

    def __init__(self, **diag: object) -> None:
        super().__init__(SECRET)
        self.diag = SimpleNamespace(
            message_primary=SECRET,
            message_detail=SECRET,
            message_hint=SECRET,
            statement=SECRET,
            **diag,
        )


def _wrapped_db_error(**diag: object) -> BaseException:
    try:
        try:
            raise FakeDbError(**diag)
        except FakeDbError as cause:
            raise StoreError(SECRET) from cause
    except StoreError as error:
        return error


def test_database_identifiers_come_from_the_diag_of_an_error_in_the_chain() -> None:
    error = _wrapped_db_error(
        sqlstate="23514", table_name="action_requests", column_name=None, constraint_name="action_status"
    )
    assert database_info(error) == ["sqlstate=23514 table=action_requests constraint=action_status"]
    assert "db: sqlstate=23514 table=action_requests constraint=action_status" in log_summary(error)
    assert "db: sqlstate=23514 table=action_requests constraint=action_status" in format_failure(error)


def test_database_info_never_shows_message_detail_hint_or_sql() -> None:
    error = _wrapped_db_error(sqlstate="23505", table_name="refunds", constraint_name="uq_key")
    text = log_summary(error) + "\n" + "\n".join(format_failure(error))
    for hidden in ("pa55word", "SELECT", "gsk_KEY", "postgresql://"):
        assert hidden not in text


def test_odd_looking_values_and_errors_without_diag_are_left_out() -> None:
    error = _wrapped_db_error(sqlstate="23514", table_name=SECRET, constraint_name="has space")
    assert database_info(error) == ["sqlstate=23514"]
    assert database_info(_chained()) == []
    assert database_info(_wrapped_db_error(sqlstate=None)) == []
