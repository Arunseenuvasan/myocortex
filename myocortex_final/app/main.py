"""
Application entry point.
Initialises all services (once, at startup) and wires them into the pipeline.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from api.routes import router
from core.pipeline import Pipeline
from db.cache_store import build_cache_store
from services.cache_service import CacheService
from services.embedding_service import EmbeddingService
from services.llm_service import build_llm
from services.pubmed_service import PubMedService
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


# ─────────────────────────────────────────────────────────────
# Lifespan: startup + shutdown
# ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")

    pubmed_service = PubMedService()
    embedding_service = EmbeddingService()
    llm = build_llm()
    cache_store = build_cache_store(settings.CACHE_BACKEND, settings.CACHE_DB_PATH)
    cache_service = CacheService(store=cache_store)

    app.state.pipeline = Pipeline(
        pubmed_service=pubmed_service,
        embedding_service=embedding_service,
        llm=llm,
        cache_service=cache_service,
    )

    logger.info("All services initialised. MyoCortex is ready.")
    yield

    # ── Shutdown ──────────────────────────────────────────
    await pubmed_service.close()
    logger.info("MyoCortex shut down cleanly.")


# ─────────────────────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Biomedical RAG research engine powered by PubMed + FAISS + LLM",
        lifespan=lifespan,
    )
    app.include_router(router, prefix="/api/v1")
    return app


app = create_app()
