"""
Generic HTTP & yt-dlp fallback source adapter.
"""

from __future__ import annotations

import hashlib
import os
import threading
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import yt_dlp
from core.decode import JobCanceledError, probe_video
from core.sources._ytdlp_helpers import (
    classify_http_error,
    classify_ytdlp_error,
    cleanup_partial_downloads,
    make_ytdlp_progress_hook,
    retry_with_backoff,
)
from core.sources.base import (
    AccessDeniedError,
    AcquiredMedia,
    AuthRequiredError,
    FormatUnavailableError,
    MediaMetadata,
    ProgressCallback,
    SourceAdapter,
    UnavailableError,
)


DIRECT_MEDIA_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".m4v")


class GenericAdapter(SourceAdapter):
    site_name = "generic"

    def can_handle(self, source: str) -> bool:
        return source.startswith(("http://", "https://"))

    def _is_direct_media(self, url: str) -> bool:
        path = urllib.parse.urlparse(url).path.lower()
        return any(path.endswith(ext) for ext in DIRECT_MEDIA_EXTS)

    def _url_hash(self, url: str) -> str:
        return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]

    def probe(self, source: str) -> MediaMetadata:
        uh = self._url_hash(source)
        if self._is_direct_media(source):
            name = Path(urllib.parse.urlparse(source).path).stem or uh
            return MediaMetadata(
                source_type="generic",
                source_uri=source,
                canonical_id=f"url:{uh}",
                title=name,
            )
        opts: Dict[str, Any] = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True, "socket_timeout": 12}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(source, download=False)
            return MediaMetadata(
                source_type="generic",
                source_uri=source,
                canonical_id=f"url:{uh}",
                title=info.get("title") or uh,
                duration=float(info.get("duration") or 0.0),
                uploader=info.get("uploader"),
                thumbnail_url=info.get("thumbnail"),
            )
        except Exception as e:
            raise classify_ytdlp_error(str(e), used_auth=False) from e

    def test_access(self, source: str) -> MediaMetadata:
        uh = self._url_hash(source)
        if self._is_direct_media(source):
            req = urllib.request.Request(source, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    if resp.status >= 400:
                        raise UnavailableError(f"HTTP {resp.status}")
            except Exception as e:
                if isinstance(e, (AccessDeniedError, AuthRequiredError, UnavailableError)):
                    raise
                # Fallback to 1-byte Range GET if server rejects HEAD
                req_get = urllib.request.Request(source, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-1"})
                try:
                    with urllib.request.urlopen(req_get, timeout=10) as resp:
                        if resp.status >= 400:
                            raise UnavailableError(f"HTTP {resp.status}")
                except Exception as ge:
                    raise classify_http_error(ge, source) from ge
            name = Path(urllib.parse.urlparse(source).path).stem or uh
            return MediaMetadata(
                source_type="generic",
                source_uri=source,
                canonical_id=f"url:{uh}",
                title=name,
            )
        return self.probe(source)

    def acquire(
        self,
        source: str,
        output_dir: Path,
        *,
        resolution: str = "480p",
        progress_cb: ProgressCallback = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> AcquiredMedia:
        output_dir.mkdir(parents=True, exist_ok=True)
        uh = self._url_hash(source)
        stem = f"url_{uh}"

        if cancel_ev is not None and cancel_ev.is_set():
            raise JobCanceledError("下載已取消")

        if self._is_direct_media(source):
            ext = Path(urllib.parse.urlparse(source).path).suffix or ".mp4"
            out_path = output_dir / f"{stem}{ext}"
            if not (out_path.exists() and out_path.stat().st_size > 10_000):
                if progress_cb:
                    progress_cb("download", 5, "下載直連影片中")
                part_path = output_dir / f"{stem}{ext}.part"
                try:
                    req = urllib.request.Request(source, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=30) as resp, part_path.open("wb") as f:
                        total = int(resp.headers.get("Content-Length") or 0)
                        downloaded = 0
                        last_pct = -1
                        while True:
                            if cancel_ev is not None and cancel_ev.is_set():
                                raise JobCanceledError("下載已取消")
                            chunk = resp.read(512 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                            downloaded += len(chunk)
                            if progress_cb and total > 0:
                                pct = 3 + int(round(min(1.0, downloaded / total) * 15))
                                if pct != last_pct:
                                    last_pct = pct
                                    progress_cb("download", pct, f"下載直連影片中 ({int(downloaded * 100 / total)}%)")
                    probe_video(str(part_path))
                    os.replace(part_path, out_path)
                except JobCanceledError:
                    part_path.unlink(missing_ok=True)
                    raise
                except Exception as e:
                    part_path.unlink(missing_ok=True)
                    if isinstance(e, (AccessDeniedError, AuthRequiredError, UnavailableError)):
                        raise
                    raise classify_http_error(e, source) from e

            info = probe_video(str(out_path))
            meta = MediaMetadata(
                source_type="generic",
                source_uri=source,
                canonical_id=f"url:{uh}",
                title=Path(urllib.parse.urlparse(source).path).stem or stem,
                duration=info.duration,
                width=info.width,
                height=info.height,
                fps=info.fps,
            )
            return AcquiredMedia(meta, str(out_path), from_cache=False)

        cached = [p for p in output_dir.glob(f"{stem}.*") if p.suffix.lower() in DIRECT_MEDIA_EXTS]
        if cached:
            meta = self.probe(source)
            return AcquiredMedia(meta, str(cached[0]), from_cache=True)

        if progress_cb:
            progress_cb("download", 5, "下載網站影片中")

        h = resolution[:-1] if resolution.endswith("p") else "480"

        def run_dl(fmt_str: str) -> Dict[str, Any]:
            if cancel_ev is not None and cancel_ev.is_set():
                raise JobCanceledError("下載已取消")
            opts: Dict[str, Any] = {
                "outtmpl": str(output_dir / f"{stem}.%(ext)s"),
                "format": fmt_str,
                "merge_output_format": "mp4",
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "ignoreerrors": False,
                "retries": 3,
                "fragment_retries": 3,
                "socket_timeout": 20,
                "progress_hooks": [make_ytdlp_progress_hook(progress_cb, cancel_ev)],
            }
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    return ydl.extract_info(source, download=True)
            except JobCanceledError:
                raise
            except Exception as e:
                raise classify_ytdlp_error(str(e), used_auth=False) from e

        info = None
        last_err: Optional[Exception] = None
        for fmt_str in (f"bestvideo[height<={h}]+bestaudio/best[height<={h}]/best", f"best[height<={h}]/best"):
            cleanup_partial_downloads(output_dir, stem)
            try:
                info = retry_with_backoff(lambda f=fmt_str: run_dl(f), max_attempts=2)
                break
            except JobCanceledError:
                cleanup_partial_downloads(output_dir, stem)
                raise
            except (AccessDeniedError, FormatUnavailableError) as e:
                last_err = e
                continue
        if info is None and last_err is not None:
            raise last_err

        cleanup_partial_downloads(output_dir, stem)
        matches = [p for p in output_dir.glob(f"{stem}.*") if p.suffix.lower() in DIRECT_MEDIA_EXTS]
        if not matches:
            raise UnavailableError(f"下載完成但找不到有效影片檔: {source}")
        try:
            probed = probe_video(str(matches[0]))
        except Exception as pe:
            matches[0].unlink(missing_ok=True)
            raise UnavailableError(f"下載的影片檔案損壞或無法解碼: {pe}") from pe

        meta = MediaMetadata(
            source_type="generic",
            source_uri=source,
            canonical_id=f"url:{uh}",
            title=(info or {}).get("title") or stem,
            duration=float((info or {}).get("duration") or probed.duration or 0.0),
            width=probed.width,
            height=probed.height,
            fps=probed.fps,
        )
        return AcquiredMedia(meta, str(matches[0]), from_cache=False)
