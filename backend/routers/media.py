"""
Media Library API routes.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Header, HTTPException, Query, UploadFile

from backend.deps import db, media_service
from backend.schemas import ImportLocalReq, ImportUrlsReq


router = APIRouter(prefix="/media", tags=["media"])


@router.get("")
def list_media(
    source_type: Optional[str] = None,
    q: Optional[str] = None,
    sort_by: str = "updated_at",
    limit: int = Query(200, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    return {"items": db.list_media(source_type=source_type, q=q, sort_by=sort_by, limit=limit, offset=offset)}


@router.post("/upload")
async def upload_media(file: UploadFile = File(...)):
    try:
        item = await media_service.save_upload(file)
        return {"item": item}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/import-local")
def import_local(req: ImportLocalReq):
    try:
        return media_service.import_local(req.paths, directory=req.directory, recursive=req.recursive)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/import-urls")
def import_urls(req: ImportUrlsReq):
    return media_service.import_urls(req.urls, probe_metadata=req.probe_metadata)


@router.get("/{media_id}/thumbnail")
def get_thumbnail(media_id: str):
    return media_service.get_thumbnail_response(media_id)


@router.get("/{media_id}/stream")
def stream_media(media_id: str, range: Optional[str] = Header(default=None)):
    return media_service.stream_video_response(media_id, range)


@router.delete("/{media_id}")
def delete_media(media_id: str):
    ok = db.delete_media(media_id)
    if not ok:
        raise HTTPException(status_code=404, detail="找不到媒體項目")
    return {"ok": True}
