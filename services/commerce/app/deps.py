"""FastAPI dependencies: database session and API-key check."""

import os
import secrets
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Security
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session

# Importing db.py also loads .env, so COMMERCE_API_KEY is available below.
from services.commerce.app.db import SessionLocal

# auto_error=False so a missing key gives our 401 (FastAPI's default is 403).
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_db() -> Iterator[Session]:
    """Give each request its own session and always close it."""
    with SessionLocal() as session:
        yield session


DbSession = Annotated[Session, Depends(get_db)]


def require_api_key(api_key: str | None = Security(api_key_header)) -> None:
    """Reject the request with 401 unless X-API-Key matches COMMERCE_API_KEY."""
    expected = os.getenv("COMMERCE_API_KEY", "")
    # Fail closed: if no key is configured, nobody gets in. Never log the key.
    if (
        not expected
        or not api_key
        or not secrets.compare_digest(api_key.encode(), expected.encode())
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
