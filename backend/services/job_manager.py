"""
In-process multi-job comparison manager with cooperative cancellation,
partial failure resilience, retry-failed, and multi-subscriber SSE broadcast.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from sse_starlette.sse import EventSourceResponse

from backend.config import CACHE_DIR
from backend.services.job_events import JobEvents
from core.pairs import pair_ids
from backend.db import Database
from backend.schemas import CreateJobReq
from backend.services.media_service import MediaService
from core.decode import JobCanceledError
from core.pipeline import VideoSimilarityEngine
from core.sources.base import SourceError
from core.sources.registry import SourceRegistry
from utils.logger import logger


class JobManager:
    def __init__(
        self,
        db: Database,
        media_service: MediaService,
        registry: Optional[SourceRegistry] = None,
        engine: Optional[VideoSimilarityEngine] = None,
    ) -> None:
        self.db = db
        self.media_service = media_service
        self.registry = registry or media_service.registry
        self.engine = engine or VideoSimilarityEngine(cache_dir=CACHE_DIR, audio_mode="fingerprint")

        self._lock = threading.RLock()
        self._cancel_flags: Dict[str, threading.Event] = {}
        self.events = JobEvents(db)
        self._broadcast = self.events.publish
        self._executor = ThreadPoolExecutor(max_workers=2)

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.events.loop = loop
        if getattr(self._executor, "_shutdown", False):
            self._executor = ThreadPoolExecutor(max_workers=2)
        recovered = self.db.recover_stale_jobs()
        if recovered:
            logger.warning("Recovered %d interrupted jobs", recovered)

    def shutdown(self) -> None:
        with self._lock:
            for ev in self._cancel_flags.values():
                ev.set()
        self._executor.shutdown(wait=True)

    async def sse_stream(self, job_id: Optional[str] = None) -> EventSourceResponse:
        return self.events.stream(job_id)

    def create_and_start_job(self, req: CreateJobReq) -> Dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        items_spec: List[Dict[str, Any]] = []
        ref_media_id: Optional[str] = None

        if req.mode == "one_to_many":
            if not req.ref_source:
                raise ValueError("1 對多比對必須指定參考影片 (ref_source)")
            ref_m = self.media_service.resolve_source_to_media(req.ref_source)
            ref_media_id = ref_m["id"]
            items_spec.append({"id": f"{job_id}_ref", "media_id": ref_m["id"], "role": "ref"})
            seen_ids = {ref_m["id"]}
            for idx, src in enumerate(req.target_sources):
                tm = self.media_service.resolve_source_to_media(src)
                if tm["id"] in seen_ids:
                    continue
                seen_ids.add(tm["id"])
                items_spec.append({"id": f"{job_id}_t{idx}", "media_id": tm["id"], "role": "target"})
            if len(items_spec) < 2:
                raise ValueError("至少需要 1 支不同的目標影片")
            total_pairs = len(items_spec) - 1
        else:
            seen_ids: set[str] = set()
            all_sources = ([req.ref_source] if req.ref_source else []) + list(req.target_sources)
            for idx, src in enumerate(all_sources):
                m = self.media_service.resolve_source_to_media(src)
                if m["id"] in seen_ids:
                    continue
                seen_ids.add(m["id"])
                items_spec.append({"id": f"{job_id}_n{idx}", "media_id": m["id"], "role": "target"})
            if len(items_spec) < 2:
                raise ValueError("批次去重至少需要 2 支不同的影片")
            n = len(items_spec)
            total_pairs = n * (n - 1) // 2

        settings = self.db.get_settings()
        cfg = {
            "resolution": req.resolution or settings.get("resolution", "480p"),
            "sample_fps": req.sample_fps if "sample_fps" in req.model_fields_set else settings.get("sample_fps"),
            "match_threshold": req.match_threshold if req.match_threshold is not None else settings.get("match_threshold", 60),
            "whisper_model": settings.get("whisper_model", "small"),
            "weights": req.weights or settings.get("weights"),
        }

        job = self.db.create_job(
            {
                "id": job_id,
                "mode": req.mode,
                "pipeline_mode": "multimodal",
                "status": "queued",
                "ref_media_id": ref_media_id,
                "config": cfg,
                "total_pairs": total_pairs,
            },
            items_spec,
        )

        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_flags[job_id] = cancel_ev

        self._executor.submit(self._run_job, job_id, cancel_ev)
        return job

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            if not ev:
                return self.db.get_job(job_id) is not None
            ev.set()
            if self.db.cancel_pending(job_id):
                self._broadcast({"type": "job_status", "job_id": job_id, "status": "canceled"})
            return True

    def retry_failed(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self.db.get_job(job_id)
            if not job:
                raise ValueError("找不到任務")
            if job_id in self._cancel_flags:
                raise ValueError("任務尚在執行或釋放資源，請稍後再試")
            if job["status"] not in ("partial", "failed", "canceled"):
                return job
            for it in job["items"]:
                if it["status"] != "completed":
                    self.db.update_job_item(it["id"], status="queued", phase="queued", percent=0,
                                            message="等待重試", error_code=None, error_detail=None)
            self.db.update_job(job_id, status="queued", failed_items=0, finished_at=None)
            cancel_ev = threading.Event()
            self._cancel_flags[job_id] = cancel_ev
            self._executor.submit(self._run_job, job_id, cancel_ev)
            return self.db.get_job(job_id)

    def _prepare_item_features(
        self,
        job_id: str,
        item: Dict[str, Any],
        pipeline_mode: str,
        cfg: Dict[str, Any],
        cancel_ev: threading.Event,
    ) -> Optional[Dict[str, Any]]:
        if cancel_ev.is_set():
            self.db.update_job_item(item["id"], status="canceled", phase="canceled", message="已取消")
            return None

        media = self.db.get_media(item["media_id"])
        if not media:
            self.db.update_job_item(item["id"], status="failed", phase="error", message="找不到媒體資料", error_code="missing_media")
            return None

        def on_prog(phase: str, pct: int, msg: str) -> None:
            with self._lock:
                if cancel_ev.is_set():
                    raise JobCanceledError("已取消")
                self.db.update_job_item(item["id"], status="running", phase=phase, percent=pct, message=msg, append_log=msg)
            self._broadcast({
                "type": "item_progress",
                "job_id": job_id,
                "item_id": item["id"],
                "media_id": media["id"],
                "role": item["role"],
                "phase": phase,
                "percent": pct,
                "msg": msg,
            })

        try:
            file_path, sub_text, sub_lang = self.media_service.prepare_media(
                media, cfg.get("resolution", "480p"), on_prog, cancel_ev, self.registry
            )

            if cancel_ev.is_set():
                self.db.update_job_item(item["id"], status="canceled", phase="canceled", message="已取消")
                return None

            feat = self.engine.extract_features(
                file_path,
                media_id=media.get("canonical_id") or media["id"],
                subtitle_text=sub_text,
                subtitle_lang=sub_lang,
                mode=pipeline_mode,
                sample_fps=cfg.get("sample_fps"),
                whisper_model=cfg.get("whisper_model"),
                progress_cb=on_prog,
                cancel_ev=cancel_ev,
            )
            with self._lock:
                if cancel_ev.is_set():
                    raise JobCanceledError("已取消")
                self.db.update_job_item(item["id"], status="completed", phase="ready", percent=100, message="特徵就緒")
            self._broadcast({
                "type": "item_progress",
                "job_id": job_id,
                "item_id": item["id"],
                "media_id": media["id"],
                "phase": "ready",
                "percent": 100,
                "msg": "特徵就緒",
            })
            return {"media_id": media["id"], "feat": feat}

        except JobCanceledError:
            self.db.update_job_item(item["id"], status="canceled", phase="canceled", message="已取消")
            return None
        except Exception as exc:
            if cancel_ev.is_set():
                self.db.update_job_item(item["id"], status="canceled", phase="canceled", message="已取消")
                return None
            code = exc.code if isinstance(exc, SourceError) else "processing_error"
            logger.warning("[Job %s] item %s failed (%s): %s", job_id, item["id"], code, exc)
            self.db.update_job_item(
                item["id"], status="failed", phase="error", percent=0, message=str(exc),
                error_code=code, error_detail=str(exc), append_log=f"[{code}] {exc}",
            )
            self._broadcast({
                "type": "item_error", "job_id": job_id, "item_id": item["id"],
                "media_id": media["id"], "error_code": code, "msg": str(exc),
            })
            return None

    def _run_job(self, job_id: str, cancel_ev: threading.Event) -> None:
        try:
            with self._lock:
                if cancel_ev.is_set():
                    self.db.cancel_pending(job_id)
                    return
                self.db.update_job(job_id, status="running", started_at=int(time.time()))
                self._broadcast({"type": "job_status", "job_id": job_id, "status": "running"})
            job = self.db.get_job(job_id)
            if not job:
                return
            cfg = job["config"]
            pipeline_mode = job["pipeline_mode"]
            items = job["items"]

            extracted: Dict[str, Dict[str, Any]] = {}
            failed_count = 0

            # Extract features for all items (reusing already-completed on retry)
            for it in items:
                if cancel_ev.is_set():
                    break
                res = self._prepare_item_features(job_id, it, pipeline_mode, cfg, cancel_ev)
                if res is not None:
                    extracted[res["media_id"]] = res["feat"]
                else:
                    if not cancel_ev.is_set():
                        failed_count += 1

            if cancel_ev.is_set():
                self.db.cancel_pending(job_id)
                self._broadcast({"type": "job_status", "job_id": job_id, "status": "canceled"})
                return

            # Compute comparisons
            existing_pairs = {
                (r["ref_media_id"], r["target_media_id"])
                for r in (job.get("results") or [])
            }
            completed_pairs = len(existing_pairs)
            weights = cfg.get("weights")

            for a_id, b_id in pair_ids(list(extracted), job["ref_media_id"]):
                if cancel_ev.is_set():
                    break
                if (a_id, b_id) in existing_pairs or (b_id, a_id) in existing_pairs:
                    continue
                comp = self.engine.compare_features(
                    extracted[a_id], extracted[b_id], mode=pipeline_mode, weights=weights,
                    match_threshold=cfg.get("match_threshold", 60.0),
                )
                with self._lock:
                    if cancel_ev.is_set():
                        break
                    completed_pairs += 1
                    row = self.db.insert_result({
                        "id": uuid.uuid4().hex[:12], "job_id": job_id,
                        "ref_media_id": a_id, "target_media_id": b_id, **comp,
                    }, completed_pairs=completed_pairs)
                    self._broadcast({"type": "result", "job_id": job_id, "result": row,
                                     "completed_pairs": completed_pairs})

            with self._lock:
                if cancel_ev.is_set():
                    self.db.cancel_pending(job_id)
                    final_status = "canceled"
                elif failed_count > 0 and completed_pairs > 0:
                    final_status = "partial"
                elif failed_count > 0 and completed_pairs == 0:
                    final_status = "failed"
                else:
                    final_status = "completed"

                self.db.update_job(
                    job_id,
                    status=final_status,
                    completed_pairs=completed_pairs,
                    failed_items=failed_count,
                    finished_at=int(time.time()),
                )
                self._broadcast({
                    "type": "job_status",
                    "job_id": job_id,
                    "status": final_status,
                    "completed_pairs": completed_pairs,
                    "failed_items": failed_count,
                })
        except Exception as e:
            with self._lock:
                if cancel_ev.is_set():
                    self.db.cancel_pending(job_id)
                    self._broadcast({"type": "job_status", "job_id": job_id, "status": "canceled"})
                else:
                    logger.exception("[Job %s] Unhandled job error: %s", job_id, e)
                    self.db.update_job(job_id, status="failed", finished_at=int(time.time()))
                    self._broadcast({"type": "job_status", "job_id": job_id, "status": "failed", "msg": str(e)})
        finally:
            with self._lock:
                if cancel_ev.is_set():
                    self.db.cancel_pending(job_id)
                self._cancel_flags.pop(job_id, None)
