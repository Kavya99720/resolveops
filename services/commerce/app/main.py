"""Commerce API app. Run from the project root:
uvicorn services.commerce.app.main:app --port 8001
"""

from fastapi import FastAPI

from services.commerce.app.routers.admin import router as admin_router
from services.commerce.app.routers.fulfilment import router as fulfilment_router
from services.commerce.app.routers.orders import router as orders_router
from services.commerce.app.routers.refunds import router as refunds_router

app = FastAPI(title="DemoMart Commerce API")
app.include_router(orders_router)
app.include_router(refunds_router)
app.include_router(fulfilment_router)
app.include_router(admin_router)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness check. No API key needed."""
    return {"status": "ok"}
