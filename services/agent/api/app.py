"""The Agent API app. Run from the project root:

    uvicorn services.agent.api.app:app --port 8002

Startup (lifespan) builds the shared, expensive pieces ONCE: LLM client, policy index, policy
config, database session factory. If anything fails, the app does not start: the error is
re-raised as "Agent API startup failed: <ExceptionType>" (never a value, URL or key) and uvicorn
exits. Operators are rows in the database (create the first one with scripts/create_operator.py).

Security notes: see deps.py (operator accounts, open demo customer login).
CORS allows exactly one origin (AGENT_CORS_ORIGIN, default http://localhost:5173).
All error bodies are fixed text; no stack trace or exception message is ever returned.
"""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from services.agent.api import routes_auth, routes_ops, routes_sessions
from services.agent.api.deps import AppState, build_real_state
from services.agent.settings import ApiSettings, load_api_settings

log = logging.getLogger("services.agent.api")

_FIELD_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,39}")


def create_app(
    build_state: Callable[[], AppState] | None = None,
    api_settings: ApiSettings | None = None,
) -> FastAPI:
    """Build the FastAPI app. Tests pass `build_state` (a fake world) and `api_settings`."""
    settings = api_settings or load_api_settings()
    make_state = build_state or (lambda: build_real_state(settings))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            app.state.agent = make_state()
        except Exception as exc:  # noqa: BLE001 - only the type is shown, never the text
            raise RuntimeError(f"Agent API startup failed: {type(exc).__name__}") from None
        yield

    app = FastAPI(title="DemoMart Agent API", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.cors_origin],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )
    app.include_router(routes_sessions.router)
    app.include_router(routes_auth.router)
    app.include_router(routes_ops.router)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Liveness check. No key needed."""
        return {"status": "ok"}

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
        """A fixed message plus field NAMES only: the values sent are never echoed back."""
        fields = sorted(
            {
                str(part)
                for error in exc.errors()
                for part in error.get("loc", ())[-1:]
                if _FIELD_NAME.fullmatch(str(part))
            }
        )
        return JSONResponse(status_code=422, content={"detail": "Invalid request", "fields": fields})

    @app.exception_handler(Exception)
    async def unexpected(_request: Request, exc: Exception) -> JSONResponse:
        """Any bug: a fixed body. The exception type (not its text) goes to the server log."""
        log.error("unhandled error: %s", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Something went wrong"})

    return app


app = create_app()
