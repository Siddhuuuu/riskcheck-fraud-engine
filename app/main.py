"""
RiskCheck — FastAPI Application
Production lifespan startup (DB schema initialization, ML bundle loading, FeatureStore warmup).
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import _risk_scorer, ensure_db_seeded, router, warmup_feature_store_from_db
from app.config import API_HOST, API_PORT, PROJECT_ROOT
from app.models.database import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize DB, load calibrated ML bundle, and warm causal streaming feature store."""
    logger.info("RiskCheck API starting up...")
    init_db()
    if os.getenv("AUTO_SEED_ON_EMPTY", "1") == "1":
        ensure_db_seeded()
    _risk_scorer.reload_model()
    warmed = warmup_feature_store_from_db()
    logger.info(
        "Ready | ML=%s | FeatureStore events=%d",
        _risk_scorer.bundle.model_version if _risk_scorer.bundle else "heuristic-fallback",
        warmed,
    )
    yield
    logger.info("RiskCheck API shutting down cleanly.")


app = FastAPI(
    title="RiskCheck API",
    description=(
        "Two-stage cascade merchant fraud screening and grounded chargeback rebuttal service. "
        "Stage 1 executes sub-5ms causal streaming features + calibrated XGBoost/LightGBM + TreeSHAP; "
        "Stage 2 performs circuit-breaker-protected LLM review and dispute drafting."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="frontend-assets")


@app.get("/")
async def root(request: Request):
    """Serve built React console for browsers; return API manifest JSON for API clients."""
    accept = request.headers.get("accept", "")
    index_html = FRONTEND_DIST / "index.html"
    if "text/html" in accept and index_html.exists():
        return FileResponse(str(index_html))
    return {
        "name": "RiskCheck",
        "version": "2.0.0",
        "tagline": "Causal sub-5ms fraud scoring and grounded chargeback defense.",
        "endpoints": {
            "ui": "/ui",
            "docs": "/docs",
            "openapi": "/openapi.json",
            "score": "POST /api/score",
            "score_batch": "POST /api/score/batch",
            "dispute": "POST /api/dispute",
            "transactions": "GET /api/transactions",
            "metrics": "GET /api/metrics",
            "chargeback_metrics": "GET /api/chargeback-metrics",
            "benchmarks": "GET /api/benchmarks",
            "generate_data": "POST /api/generate-data",
            "evaluate": "POST /api/evaluate",
            "health": "GET /api/health",
        },
    }


@app.get("/ui")
async def ui_index():
    """Direct entrypoint for the compiled RiskCheck web application."""
    index_html = FRONTEND_DIST / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html))
    return {
        "detail": "Frontend bundle not built yet. Run `cd frontend && npm install && npm run build`.",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=API_HOST, port=API_PORT, reload=True)
