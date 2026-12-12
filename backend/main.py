"""
FastAPI V2 Application Entrypoint.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.deps import job_manager
from backend.routers import jobs, media, reviews, settings
from core.cache import APP_VERSION, PIPELINE_VERSION


@asynccontextmanager
async def lifespan(app: FastAPI):
    job_manager.bind_loop(asyncio.get_running_loop())
    try:
        yield
    finally:
        job_manager.shutdown()


app = FastAPI(
    title="Video Similarity Studio API",
    version=APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(127\.0\.0\.1|localhost)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"ok": True, "version": APP_VERSION, "pipeline_version": PIPELINE_VERSION}


app.include_router(media.router, prefix="/api")
app.include_router(jobs.router, prefix="/api")
app.include_router(reviews.router, prefix="/api")
app.include_router(settings.router, prefix="/api")
