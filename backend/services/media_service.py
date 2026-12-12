"""
Media Library service: local import, upload, URL import, thumbnails, and HTTP Range streaming.
"""

from __future__ import annotations

import hashlib
import mimetypes
import os
import shutil
import threading
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from fastapi import HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from backend.config import DOWNLOADS_DIR, THUMBNAILS_DIR, UPLOADS_DIR
from backend.db import Database
from core.cache import file_sha256_fast, legacy_local_id
from core.decode import JobCanceledError, generate_thumbnail, probe_video
from core.sources.base import GeoBlockedError, UnavailableError
from core.sources.local import find_sidecar, scan_local_directory
from core.sources.registry import SourceRegistry


class MediaService:
    def __init__(self, db: Database, registry: Optional[SourceRegistry] = None) -> None:
        self.db = db
        self._legacy_paths = db.legacy_local_paths()
        self._source_locks = [threading.Lock() for _ in range(64)]
        self.registry = registry or SourceRegistry()
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
        DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

    def _new_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def _ensure_thumbnail(self, media_id: str, file_path: Optional[str]) -> Optional[str]:
        if not file_path or not Path(file_path).exists():
            return None
        out = THUMBNAILS_DIR / f"{media_id}.jpg"
        if out.exists() and out.stat().st_size > 0:
            return str(out)
        gen = generate_thumbnail(file_path, out)
        return str(gen) if gen else None

    def _reuse_legacy(self, path: Path, digest: str) -> Optional[Path]:
        if not self._legacy_paths:
            return None
        hint = legacy_local_id(path)
        previous = self._legacy_paths.get(hint)
        if not previous:
            return None
        candidate = Path(previous)
        try:
            if file_sha256_fast(previous) != digest:
                return None
        except OSError:
            return None
        if self.db.upgrade_local_id(hint, previous, digest):
            self._legacy_paths.pop(hint, None)
            return candidate
        return None

    def register_local_file(self, path_str: str) -> Dict[str, Any]:
        meta = self.registry.probe(path_str)
        self._reuse_legacy(Path(meta.source_uri), meta.extra["sha256"])
        mid = self._new_id()
        item = self.db.upsert_media({
            "id": mid,
            "source_type": "local",
            "source_uri": meta.source_uri,
            "canonical_id": meta.canonical_id,
            "title": meta.title,
            "duration": meta.duration,
            "width": meta.width,
            "height": meta.height,
            "fps": meta.fps,
            "file_path": meta.source_uri,
            "sha256": meta.extra.get("sha256"),
            "status": "ready",
            "metadata": meta.extra,
        })
        thumb = self._ensure_thumbnail(item["id"], item.get("file_path"))
        if thumb and not item.get("thumbnail_path"):
            item = self.db.upsert_media({**item, "thumbnail_path": thumb})
        return item

    def import_local(self, paths: List[str], directory: Optional[str] = None, recursive: bool = False) -> Dict[str, Any]:
        targets = list(paths)
        if directory:
            targets.extend(str(p) for p in scan_local_directory(directory, recursive=recursive))
        imported: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        for p in dict.fromkeys(targets):
            try:
                imported.append(self.register_local_file(p))
            except Exception as e:
                errors.append({"source": p, "error": str(e)})
        return {"imported": imported, "errors": errors}

    async def save_upload(self, file: UploadFile) -> Dict[str, Any]:
        return await run_in_threadpool(self._store_upload, file)

    def _store_upload(self, file: UploadFile) -> Dict[str, Any]:
        ext = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
        dest = UPLOADS_DIR / f"up_{uuid.uuid4().hex}{ext}"
        try:
            with dest.open("xb") as f:
                shutil.copyfileobj(file.file, f, length=1024 * 1024)
            info = probe_video(str(dest))
            sha = file_sha256_fast(str(dest))
            final_dest = UPLOADS_DIR / f"{sha}{ext}"
            previous = self._reuse_legacy(dest, sha)
            if previous and previous.parent == UPLOADS_DIR:
                final_dest = previous
            elif not final_dest.exists():
                os.replace(dest, final_dest)
        finally:
            dest.unlink(missing_ok=True)
        title = Path(file.filename or final_dest.name).stem
        mid = self._new_id()
        item = self.db.upsert_media({
            "id": mid,
            "source_type": "local",
            "source_uri": str(final_dest),
            "canonical_id": f"local:{sha}",
            "title": title,
            "duration": info.duration,
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "file_path": str(final_dest),
            "sha256": sha,
            "status": "ready",
            "metadata": {"original_filename": file.filename},
        })
        thumb = self._ensure_thumbnail(item["id"], str(final_dest))
        if thumb:
            item = self.db.upsert_media({**item, "thumbnail_path": thumb})
        return item

    def import_urls(self, urls: List[str], probe_metadata: bool = True) -> Dict[str, Any]:
        imported: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        for raw in dict.fromkeys(urls):
            u = raw.strip()
            if not u:
                continue
            if not u.lower().startswith(("http://", "https://")):
                errors.append({"source": u, "error": "無效網址格式（僅支援 http:// 或 https://）"})
                continue
            try:
                adapter = self.registry.resolve(u)
                if probe_metadata:
                    try:
                        meta = adapter.probe(u)
                    except (UnavailableError, GeoBlockedError):
                        raise
                    except Exception:
                        meta = None
                else:
                    meta = None

                if meta is not None:
                    item = self.db.upsert_media({
                        "id": self._new_id(),
                        "source_type": meta.source_type,
                        "source_uri": meta.source_uri,
                        "canonical_id": meta.canonical_id,
                        "title": meta.title,
                        "duration": meta.duration,
                        "width": meta.width,
                        "height": meta.height,
                        "fps": meta.fps,
                        "status": "pending_download",
                        "metadata": {"uploader": meta.uploader, "thumbnail_url": meta.thumbnail_url},
                    })
                else:
                    uh = hashlib.sha1(u.encode("utf-8")).hexdigest()[:12]
                    item = self.db.upsert_media({
                        "id": self._new_id(),
                        "source_type": adapter.site_name,
                        "source_uri": u,
                        "canonical_id": f"{adapter.site_name}:{uh}",
                        "title": u,
                        "status": "pending_download",
                        "metadata": {},
                    })
                imported.append(item)
            except Exception as e:
                errors.append({"source": u, "error": str(e)})
        return {"imported": imported, "errors": errors}

    def resolve_source_to_media(self, source_or_id: str) -> Dict[str, Any]:
        existing = self.db.get_media(source_or_id)
        if existing:
            return existing
        s = source_or_id.strip()
        adapter = self.registry.resolve(s)
        if adapter.site_name == "local":
            return self.register_local_file(s)
        res = self.import_urls([s], probe_metadata=True)
        if res["imported"]:
            return res["imported"][0]
        err = res["errors"][0]["error"] if res["errors"] else "無法匯入來源"
        raise ValueError(err)

    def prepare_media(self, media, resolution, progress, cancel, registry):
        """Serialize downloads for a source and recheck storage after waiting."""
        lock = self._source_locks[hash(media["canonical_id"] or media["id"]) % len(self._source_locks)]
        while not lock.acquire(timeout=0.2):
            if cancel.is_set():
                raise JobCanceledError("已取消")
        try:
            if cancel.is_set():
                raise JobCanceledError("已取消")
            media = self.db.get_media(media["id"])
            if not media:
                raise ValueError("找不到媒體資料")
            path = media.get("file_path")
            if path and Path(path).is_file():
                sub, lang = find_sidecar(Path(path))
                if media["source_type"] == "youtube":
                    adapter = registry.resolve(media["source_uri"])
                    sub, lang = adapter.subtitles_for_file(media["source_uri"], Path(path), sub, lang)
                return path, sub, lang

            progress("download", 5, f"取得來源影片 {media['title']}")
            acquired = registry.acquire(media["source_uri"], DOWNLOADS_DIR, resolution=resolution,
                                        progress_cb=progress, cancel_ev=cancel)
            path = acquired.file_path
            info = probe_video(path)
            thumb = generate_thumbnail(path, THUMBNAILS_DIR / f"{media['id']}.jpg")
            self.db.upsert_media({
                **media, "title": acquired.metadata.title or media["title"],
                "duration": info.duration or acquired.metadata.duration,
                "width": info.width or acquired.metadata.width, "height": info.height or acquired.metadata.height,
                "fps": info.fps, "file_path": path,
                "thumbnail_path": str(thumb) if thumb else media.get("thumbnail_path"), "status": "ready",
            })
            return path, acquired.subtitle_text, acquired.subtitle_lang
        finally:
            lock.release()

    def get_thumbnail_response(self, media_id: str) -> FileResponse:
        m = self.db.get_media(media_id)
        if not m:
            raise HTTPException(status_code=404, detail="找不到媒體項目")
        tp = m.get("thumbnail_path")
        if tp and Path(tp).exists():
            return FileResponse(tp, media_type="image/jpeg")
        if m.get("file_path") and Path(m["file_path"]).exists():
            gen = self._ensure_thumbnail(media_id, m["file_path"])
            if gen:
                self.db.upsert_media({**m, "thumbnail_path": gen})
                return FileResponse(gen, media_type="image/jpeg")
        thumb_url = (m.get("metadata") or {}).get("thumbnail_url")
        if isinstance(thumb_url, str) and thumb_url.startswith(("http://", "https://")):
            out = THUMBNAILS_DIR / f"{media_id}.jpg"
            try:
                req = urllib.request.Request(thumb_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = resp.read()
                if len(data) > 256:
                    out.write_bytes(data)
                    self.db.upsert_media({**m, "thumbnail_path": str(out)})
                    return FileResponse(str(out), media_type="image/jpeg")
            except Exception:
                pass
        raise HTTPException(status_code=404, detail="尚未產生縮圖")

    def stream_video_response(self, media_id: str, range_header: Optional[str]) -> StreamingResponse:
        m = self.db.get_media(media_id)
        if not m or not m.get("file_path") or not Path(m["file_path"]).exists():
            raise HTTPException(status_code=404, detail="找不到本機影片檔案（網站影片請先下載或執行比對）")
        path = Path(m["file_path"])
        file_size = path.stat().st_size
        mime_type = mimetypes.guess_type(str(path))[0] or "video/mp4"

        start, end = 0, file_size - 1
        status_code = 200
        if range_header:
            import re
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if match and any(match.groups()) and len(range_header) <= 64:
                first, last = match.groups()
                if first:
                    start = int(first)
                    if last:
                        end = min(int(last), end)
                else:
                    start = max(0, file_size - int(last))
            else:
                start = file_size
            if start > end:
                raise HTTPException(status_code=416, detail="Requested Range Not Satisfiable",
                                    headers={"Content-Range": f"bytes */{file_size}"})
            status_code = 206

        length = end - start + 1

        def iter_file() -> Generator[bytes, None, None]:
            chunk_size = 512 * 1024
            with path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    data = f.read(min(chunk_size, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(length),
        }
        if status_code == 206:
            headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"

        return StreamingResponse(iter_file(), status_code=status_code, media_type=mime_type, headers=headers)
