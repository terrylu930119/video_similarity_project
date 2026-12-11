"""
Human Review Triage API routes.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.deps import db
from backend.schemas import BatchReviewReq, ReviewUpdateReq


router = APIRouter(prefix="/results", tags=["reviews"])


@router.patch("/{result_id}/review")
def update_review(result_id: str, req: ReviewUpdateReq):
    updated = db.update_review(result_id, req.review_status, req.review_note)
    if not updated:
        raise HTTPException(status_code=404, detail="找不到比對結果")
    return {"result": updated}


@router.post("/batch-review")
def batch_review(req: BatchReviewReq):
    updated = []
    for rid in req.result_ids:
        res = db.update_review(rid, req.review_status, req.review_note)
        if res:
            updated.append(res)
    return {"updated_count": len(updated)}
