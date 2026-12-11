"""
In-process multi-job comparison manager with cooperative cancellation,
partial failure resilience, retry-failed, and multi-subscriber SSE broadcast.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from sse_starlette.sse import EventSourceResponse

from backend.config import CACHE_DIR, DOWNLOADS_DIR, THUMBNAILS_DIR
from backend.db import Database
from backend.schemas import CreateJobReq
from backend.services.media_service import MediaService
from core.decode import JobCanceledError, generate_thumbnail, probe_video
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
        self.registry = registry or SourceRegistry()
        self.engine = engine or VideoSimilarityEngine(cache_dir=CACHE_DIR, audio_mode="fingerprint")

        self._lock = threading.Lock()
        self._cancel_flags: Dict[str, threading.Event] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._subscribers: Set[asyncio.Queue] = set()
        self._executor = ThreadPoolExecutor(max_workers=2)
        recovered = self.db.recover_stale_jobs()
        if recovered:
            logger.warning(f"[JobManager] Recovered {recovered} interrupted jobs from previous session.")

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if getattr(self._executor, "_shutdown", False):
            self._executor = ThreadPoolExecutor(max_workers=2)
        self.db.recover_stale_jobs()

    def shutdown(self) -> None:
        for ev in self._cancel_flags.values():
            ev.set()
        self._executor.shutdown(wait=False)

    def _broadcast(self, event: Dict[str, Any]) -> None:
        event.setdefault("ts", int(time.time() * 1000))
        if not self._loop or self._loop.is_closed():
            return
        for q in list(self._subscribers):
            try:
                self._loop.call_soon_threadsafe(q.put_nowait, event)
            except Exception:
                pass

    async def sse_stream(self, job_id: Optional[str] = None) -> EventSourceResponse:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        self._subscribers.add(q)

        # Replay snapshot if job_id specified
        if job_id:
            snap = self.db.get_job(job_id)
            if snap:
                await q.put({"type": "snapshot", "job_id": job_id, "job": snap, "ts": int(time.time() * 1000)})

        async def gen():
            try:
                while True:
                    ev = await q.get()
                    if job_id and ev.get("job_id") != job_id:
                        continue
                    yield {"event": "message", "data": json.dumps(ev, ensure_ascii=False)}
            finally:
                self._subscribers.discard(q)

        return EventSourceResponse(gen())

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
            for idx, src in enumerate(req.target_sources):
                tm = self.media_service.resolve_source_to_media(src)
                if tm["id"] == ref_m["id"]:
                    continue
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
            "sample_fps": req.sample_fps,
            "match_threshold": req.match_threshold,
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
            if ev:
                ev.set()
        job = self.db.get_job(job_id)
        if not job:
            return False
        if job["status"] in ("queued", "running"):
            self.db.update_job(job_id, status="canceled", finished_at=int(time.time()))
            self._broadcast({"type": "job_status", "job_id": job_id, "status": "canceled"})
        return True

    def retry_failed(self, job_id: str) -> Dict[str, Any]:
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError("找不到任務")
        failed = [it for it in job["items"] if it["status"] == "failed"]
        if not failed:
            return job
        for it in failed:
            self.db.update_job_item(it["id"], status="queued", phase="queued", percent=0, message="等待重試", error_code=None, error_detail=None)
        self.db.update_job(job_id, status="queued", failed_items=0, finished_at=None)
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_flags[job_id] = cancel_ev
        self._executor.submit(self._run_job, job_id, cancel_ev, retry_only=True)
        return self.db.get_job(job_id)  # type: ignore[return-value]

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
            file_path = media.get("file_path")
            sub_text = None
            sub_lang = None
            if not file_path or not Path(file_path).exists():
                on_prog("download", 5, f"取得來源影片: {media['title']}")
                acq = self.registry.acquire(
                    media["source_uri"],
                    DOWNLOADS_DIR,
                    resolution=cfg.get("resolution", "480p"),
                    progress_cb=on_prog,
                    cancel_ev=cancel_ev,
                )
                file_path = acq.file_path
                sub_text = acq.subtitle_text
                sub_lang = acq.subtitle_lang
                info = probe_video(file_path)
                thumb = generate_thumbnail(file_path, THUMBNAILS_DIR / f"{media['id']}.jpg")
                self.db.upsert_media({
                    **media,
                    "title": acq.metadata.title or media["title"],
                    "duration": info.duration or acq.metadata.duration,
                    "width": info.width or acq.metadata.width,
                    "height": info.height or acq.metadata.height,
                    "fps": info.fps,
                    "file_path": file_path,
                    "thumbnail_path": str(thumb) if thumb else media.get("thumbnail_path"),
                    "status": "ready",
                })
            else:
                fp_obj = Path(file_path)
                sub_text, sub_lang = self._find_local_sidecar_sub(fp_obj)
                if (
                    not sub_text
                    and media.get("source_type") == "youtube"
                    and media.get("source_uri")
                ):
                    from core.sources.youtube import YouTubeAdapter

                    yt_adapter = next(
                        (a for a in self.registry.adapters if isinstance(a, YouTubeAdapter)),
                        None,
                    )
                    if yt_adapter is not None:
                        sub_text, sub_lang = yt_adapter._find_best_sub(fp_obj.parent, fp_obj.stem)
                        if not sub_text:
                            sub_text, sub_lang = yt_adapter._try_fetch_subtitles(
                                media["source_uri"], fp_obj.parent, fp_obj.stem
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
                progress_cb=on_prog,
                cancel_ev=cancel_ev,
            )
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
        except SourceError as se:
            logger.warning(f"[Job {job_id}] SourceError on {media['source_uri']}: {se}")
            self.db.update_job_item(
                item["id"],
                status="failed",
                phase="error",
                percent=0,
                message=str(se),
                error_code=se.code,
                error_detail=str(se),
                append_log=f"[{se.code}] {se}",
            )
            self._broadcast({
                "type": "item_error",
                "job_id": job_id,
                "item_id": item["id"],
                "media_id": media["id"],
                "error_code": se.code,
                "msg": str(se),
            })
            return None
        except Exception as e:
            logger.error(f"[Job {job_id}] Error on {media['source_uri']}: {e}")
            self.db.update_job_item(
                item["id"],
                status="failed",
                phase="error",
                percent=0,
                message=str(e),
                error_code="processing_error",
                error_detail=str(e),
                append_log=f"[error] {e}",
            )
            self._broadcast({
                "type": "item_error",
                "job_id": job_id,
                "item_id": item["id"],
                "media_id": media["id"],
                "error_code": "processing_error",
                "msg": str(e),
            })
            return None

    @staticmethod
    def _find_local_sidecar_sub(video_path: Path) -> tuple[Optional[str], Optional[str]]:
        """Discover local .vtt/.srt sidecar subtitles matching <stem>.<ext> or <stem>.<lang>.<ext>."""
        parent, stem = video_path.parent, video_path.stem
        for ext in ("vtt", "srt"):
            exact = parent / f"{stem}.{ext}"
            if exact.exists() and exact.stat().st_size > 10:
                return exact.read_text(encoding="utf-8", errors="ignore"), None
            for cand in sorted(parent.glob(f"{stem}.*.{ext}")):
                if cand.stat().st_size > 10:
                    parts = cand.stem.split(".")
                    lang = parts[-1] if len(parts) >= 2 else None
                    return cand.read_text(encoding="utf-8", errors="ignore"), lang
        return None, None

    def _run_job(self, job_id: str, cancel_ev: threading.Event, retry_only: bool = False) -> None:
        self.db.update_job(job_id, status="running", started_at=int(time.time()))
        self._broadcast({"type": "job_status", "job_id": job_id, "status": "running"})

        try:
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
                self.db.update_job(job_id, status="canceled", finished_at=int(time.time()))
                self._broadcast({"type": "job_status", "job_id": job_id, "status": "canceled"})
                return

            # Compute comparisons
            existing_pairs = {
                (r["ref_media_id"], r["target_media_id"])
                for r in (job.get("results") or [])
            }
            completed_pairs = len(existing_pairs)
            weights = cfg.get("weights")

            if job["mode"] == "one_to_many":
                ref_id = job["ref_media_id"]
                ref_feat = extracted.get(ref_id)
                if ref_feat is not None:
                    targets = [it["media_id"] for it in items if it["role"] == "target" and it["media_id"] in extracted]
                    for tid in targets:
                        if cancel_ev.is_set():
                            break
                        if retry_only and (ref_id, tid) in existing_pairs:
                            continue
                        comp = self.engine.compare_features(ref_feat, extracted[tid], mode=pipeline_mode, weights=weights)
                        row = self.db.insert_result({
                            "id": uuid.uuid4().hex[:12],
                            "job_id": job_id,
                            "ref_media_id": ref_id,
                            "target_media_id": tid,
                            **comp,
                        })
                        completed_pairs += 1
                        self.db.update_job(job_id, completed_pairs=completed_pairs)
                        self._broadcast({"type": "result", "job_id": job_id, "result": row, "completed_pairs": completed_pairs})
            else:
                mids = [it["media_id"] for it in items if it["media_id"] in extracted]
                for i in range(len(mids)):
                    for j in range(i + 1, len(mids)):
                        if cancel_ev.is_set():
                            break
                        a_id, b_id = mids[i], mids[j]
                        if retry_only and ((a_id, b_id) in existing_pairs or (b_id, a_id) in existing_pairs):
                            continue
                        comp = self.engine.compare_features(extracted[a_id], extracted[b_id], mode=pipeline_mode, weights=weights)
                        row = self.db.insert_result({
                            "id": uuid.uuid4().hex[:12],
                            "job_id": job_id,
                            "ref_media_id": a_id,
                            "target_media_id": b_id,
                            **comp,
                        })
                        completed_pairs += 1
                        self.db.update_job(job_id, completed_pairs=completed_pairs)
                        self._broadcast({"type": "result", "job_id": job_id, "result": row, "completed_pairs": completed_pairs})

            if cancel_ev.is_set():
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
            logger.exception(f"[Job {job_id}] Unhandled job error: {e}")
            self.db.update_job(job_id, status="failed", finished_at=int(time.time()))
            self._broadcast({"type": "job_status", "job_id": job_id, "status": "failed", "msg": str(e)})
        finally:
            with self._lock:
                self._cancel_flags.pop(job_id, None)
