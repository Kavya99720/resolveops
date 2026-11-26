"""Idempotency-Key helpers shared by the refund, reshipment and courier-ticket endpoints."""

from fastapi import HTTPException
from psycopg.errors import UniqueViolation
from sqlalchemy.exc import IntegrityError

MAX_KEY_LENGTH = 128
CONFLICT_DETAIL = "Idempotency-Key was already used with a different request"


def clean_key(key: str | None) -> str:
    """Return the trimmed Idempotency-Key, or raise 400."""
    key = (key or "").strip()
    if not key or len(key) > MAX_KEY_LENGTH:
        raise HTTPException(
            status_code=400,
            detail="Idempotency-Key header is required (1-128 characters)",
        )
    return key


def key_conflict() -> HTTPException:
    """The 409 for a key that was already used with a different request body."""
    return HTTPException(status_code=409, detail=CONFLICT_DETAIL)


def is_key_clash(exc: IntegrityError, constraint_name: str) -> bool:
    """True only for a unique violation on the given idempotency-key constraint."""
    orig = exc.orig
    return (
        isinstance(orig, UniqueViolation)
        and orig.diag.constraint_name == constraint_name
    )
