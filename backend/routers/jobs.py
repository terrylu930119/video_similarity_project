"""
Comparison Jobs & SSE Event Stream API routes.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from backend.deps import db, job_manager
from backend.schemas import CreateJobReq
from core.sources.base import SourceError


router = APIRouter(tags=["jobs"])


@router.get("/events")
async def global_events():
    return await job_manager.sse_stream(job_id=None)


@router.post("/jobs")
def create_job(req: CreateJobReq):
    try:
        job = job_manager.create_and_start_job(req)
        return {"job": job}
    except (SourceError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/jobs")
def list_jobs(limit: int = 50):
    return {"jobs": db.list_jobs(limit=limit)}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="找不到任務")
    return {"job": job}


@router.get("/jobs/{job_id}/events")
async def job_events(job_id: str):
    return await job_manager.sse_stream(job_id=job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    ok = job_manager.cancel_job(job_id)
    if not ok:
        raise HTTPException(status_code=404, detail="找不到任務")
    return {"ok": True}


@router.post("/jobs/{job_id}/retry-failed")
def retry_failed(job_id: str):
    try:
        job = job_manager.retry_failed(job_id)
        return {"job": job}
    except ValueError as e:
        raise HTTPException(status_code=409 if db.get_job(job_id) else 404, detail=str(e))


@router.get("/jobs/{job_id}/export")
def export_job(job_id: str, format: Literal["json", "csv"] = "json"):
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="找不到任務")

    if format == "json":
        return JSONResponse(
            content=job,
            headers={"Content-Disposition": f'attachment; filename="job_{job_id}.json"'},
        )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "result_id", "ref_title", "target_title", "overall_score",
        "visual_score", "visual_status",
        "audio_score", "audio_status",
        "text_score", "text_status", "text_relation",
        "match_type", "coverage_ref", "coverage_target", "speed_ratio", "lag_seconds",
        "review_status", "review_note",
    ])
    for r in job.get("results", []):
        mods = r.get("modalities") or {}
        v_mod = mods.get("visual") or {}
        a_mod = mods.get("audio") or {}
        t_mod = mods.get("text") or {}
        aud_ok = a_mod.get("available", r.get("audio_available", True)) and a_mod.get("score") is not None
        txt_ok = t_mod.get("available", r.get("text_meaningful", False)) and t_mod.get("score") is not None
        writer.writerow([
            r["id"], r.get("ref_title", ""), r.get("target_title", ""),
            r["overall_score"],
            r["visual_score"], v_mod.get("status", "matched"),
            (a_mod.get("score") if aud_ok else ""), a_mod.get("status", "unavailable" if not aud_ok else "matched"),
            (t_mod.get("score") if txt_ok else ""), t_mod.get("status", r.get("text_status", "")), t_mod.get("relation", ""),
            r["match_type"], r["coverage_ref"], r["coverage_target"],
            r["speed_ratio"], r["lag_seconds"], r["review_status"], r["review_note"],
        ])
    data = buf.getvalue().encode("utf-8-sig")
    return StreamingResponse(
        io.BytesIO(data),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="job_{job_id}.csv"'},
    )
