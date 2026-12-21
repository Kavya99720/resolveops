"""Operator sign-in endpoints: login, who am I, logout.

Login is the only ops route that needs no token. Every refusal is the same fixed 401 (see
services/agent/auth/operators.py), the password is never logged or echoed, and the response is
marked no-store. The token goes back once, in the JSON body.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from services.agent.api.deps import OpsDb, OpsUserDep, State, auth_policy, bearer_token
from services.agent.auth import operators

router = APIRouter(prefix="/api/ops/auth", tags=["ops-auth"])


class LoginIn(BaseModel):
    """Username and password. Lengths are capped so a huge body cannot cost a huge hash."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


class SessionOut(BaseModel):
    """What the console needs after a sign-in."""

    username: str
    role: str
    expires_at: datetime


class LoginOut(SessionOut):
    """SessionOut plus the token (only ever sent here)."""

    token: str


@router.post("/login", response_model=LoginOut)
def login(body: LoginIn, state: State, db: OpsDb, response: Response) -> LoginOut:
    """Sign in. 401 with one fixed message for every refusal."""
    response.headers["Cache-Control"] = "no-store"
    result = operators.login(db, body.username, body.password, state.auth_now(), auth_policy(state))
    if result is None:
        raise HTTPException(status_code=401, detail=operators.INVALID_LOGIN_MESSAGE)
    return LoginOut(
        token=result.token,
        username=result.identity.username,
        role=str(result.identity.role),
        expires_at=result.expires_at,
    )


@router.get("/me", response_model=SessionOut)
def me(
    user: OpsUserDep,
    state: State,
    db: OpsDb,
    authorization: Annotated[str | None, Header()] = None,
) -> SessionOut:
    """The signed-in operator and when the sign-in ends."""
    found = operators.authenticate(db, bearer_token(authorization) or "", state.auth_now())
    expires_at = found[1] if found else state.auth_now()
    return SessionOut(username=user.username, role=str(user.role), expires_at=expires_at)


@router.post("/logout", status_code=204)
def logout(
    user: OpsUserDep,  # a bad token is a 401 first
    state: State,
    db: OpsDb,
    authorization: Annotated[str | None, Header()] = None,
) -> Response:
    """End this sign-in."""
    operators.logout(db, bearer_token(authorization) or "", state.auth_now())
    return Response(status_code=204)
