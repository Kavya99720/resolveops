"""Admin endpoint: reseed the demo data. Needs the API key AND ALLOW_ADMIN_RESET=1."""

import os

from fastapi import APIRouter, Depends, HTTPException

from services.commerce.app.deps import DbSession, require_api_key
from services.commerce.app.schemas import ResetResult
from services.commerce.app.seed import reset_and_seed

# The key check runs first (401), then the switch below (403).
router = APIRouter(prefix="/admin", dependencies=[Depends(require_api_key)])


@router.post("/reset", response_model=ResetResult)
def reset(db: DbSession) -> ResetResult:
    """Wipe all commerce data and reload the seed. Returns row counts."""
    if os.getenv("ALLOW_ADMIN_RESET") != "1":
        raise HTTPException(status_code=403, detail="Admin reset is disabled")
    counts = reset_and_seed(db)
    db.commit()
    return ResetResult(row_counts=counts)
