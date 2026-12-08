"""
RiskCheck — FastAPI Application
Main entry point for the backend API server.
"""
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.models.database import init_db
from app.config import API_HOST, API_PORT

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="RiskCheck API",
    description=(
        "Merchant fraud screening and chargeback defense service. "
        "Scores transactions for return/refund fraud risk and generates "
        "chargeback dispute evidence responses."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow all for demo
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router)


@app.on_event("startup")
async def startup():
    """Initialize database on startup."""
    logger.info("🛡️  RiskCheck API starting up...")
    init_db()
    logger.info("📦 Database initialized.")
    logger.info(f"🚀 API ready at http://{API_HOST}:{API_PORT}")
    logger.info("📖 Docs at http://localhost:8000/docs")


@app.get("/")
async def root():
    """Root endpoint — API info."""
    return {
        "name": "RiskCheck",
        "tagline": "Pre-fulfillment order risk scoring and post-transaction chargeback defense.",
        "version": "1.0.0",
        "endpoints": {
            "docs": "/docs",
            "score": "POST /api/score",
            "dispute": "POST /api/dispute",
            "transactions": "GET /api/transactions",
            "metrics": "GET /api/metrics",
            "generate_data": "POST /api/generate-data",
            "evaluate": "POST /api/evaluate",
            "health": "GET /api/health",
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=API_HOST, port=API_PORT, reload=True)
