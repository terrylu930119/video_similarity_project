"""
Bilibili source adapter: cookie-free official web-interface API for metadata +
cookie-free yt-dlp stream download, with optional per-site Vault session.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import yt_dlp
from backend.services.credential_vault import CredentialVault
from core.decode import JobCanceledError, probe_video
from core.sources._ytdlp_helpers import (
    classify_ytdlp_error,
    cleanup_partial_downloads,
    make_ytdlp_progress_hook,
    retry_with_backoff,
    temporary_cookie_file,
)
from core.sources.base import (
    AccessDeniedError,
    AcquiredMedia,
    AuthRequiredError,
    FormatUnavailableError,
    MediaMetadata,
    ProgressCallback,
    SessionExpiredError,
    SourceAdapter,
    UnavailableError,
)


BV_RE = re.compile(r"(BV[a-zA-Z0-9]+)")


def extract_bvid(url: str) -> Optional[str]:
    m = BV_RE.search(url)
    return m.group(1) if m else None


class BilibiliAdapter(SourceAdapter):
    site_name = "bilibili"

    def __init__(self, vault: Optional[CredentialVault] = None) -> None:
        self.vault = vault or CredentialVault()

    def can_handle(self, source: str) -> bool:
        low = source.lower()
        return ("bilibili.com" in low or "b23.tv" in low) and source.startswith(("http://", "https://"))

    def _probe_public_api(self, url: str, bvid: str) -> Optional[MediaMetadata]:
        try:
            api_url = f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
            req = urllib.request.Request(
                api_url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    "Referer": "https://www.bilibili.com",
                },
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if payload.get("code") != 0 or not payload.get("data"):
                return None
            d = payload["data"]
            dim = d.get("dimension") or {}
            return MediaMetadata(
                source_type="bilibili",
                source_uri=url,
                canonical_id=f"bilibili:{bvid}",
                title=d.get("title") or bvid,
                duration=float(d.get("duration") or 0.0),
                width=int(dim.get("width") or 0),
                height=int(dim.get("height") or 0),
                uploader=(d.get("owner") or {}).get("name"),
                thumbnail_url=d.get("pic"),
            )
        except Exception:
            return None

    def _resolve_b23(self, url: str) -> str:
        if "b23.tv" not in url.lower():
            return url
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                return resp.geturl() or url
        except Exception:
            return url

    def probe(self, source: str) -> MediaMetadata:
        resolved = self._resolve_b23(source)
        bvid = extract_bvid(resolved)
        if bvid:
            meta = self._probe_public_api(source, bvid)
            if meta is not None:
                return meta

        opts: Dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
            "socket_timeout": 12,
            "http_headers": {"Referer": "https://www.bilibili.com"},
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(resolved, download=False)
            cid = info.get("id") or bvid or source
            return MediaMetadata(
                source_type="bilibili",
                source_uri=source,
                canonical_id=f"bilibili:{cid}",
                title=info.get("title") or cid,
                duration=float(info.get("duration") or 0.0),
                width=int(info.get("width") or 0),
                height=int(info.get("height") or 0),
                uploader=info.get("uploader"),
                thumbnail_url=info.get("thumbnail"),
            )
        except Exception as e:
            raise classify_ytdlp_error(str(e), used_auth=False) from e

    def test_access(self, source: str) -> MediaMetadata:
        """Verify Bilibili stream formats via yt-dlp."""
        resolved = self._resolve_b23(source)
        bvid = extract_bvid(resolved)
        opts: Dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
            "socket_timeout": 12,
            "http_headers": {"Referer": "https://www.bilibili.com"},
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(resolved, download=False)
            if not (info or {}).get("formats"):
                raise FormatUnavailableError("無法取得 Bilibili 可下載串流格式")
            cid = info.get("id") or bvid or source
            return MediaMetadata(
                source_type="bilibili",
                source_uri=source,
                canonical_id=f"bilibili:{cid}",
                title=info.get("title") or cid,
                duration=float(info.get("duration") or 0.0),
                width=int(info.get("width") or 0),
                height=int(info.get("height") or 0),
                uploader=info.get("uploader"),
                thumbnail_url=info.get("thumbnail"),
            )
        except Exception as e:
            raise classify_ytdlp_error(str(e), used_auth=False) from e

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
        resolved = self._resolve_b23(source)
        bvid = extract_bvid(resolved) or f"bili_{abs(hash(source)) % 1000000}"
        stem = f"bilibili_{bvid}"
        cached_mp4 = output_dir / f"{stem}.mp4"

        if cached_mp4.exists() and cached_mp4.stat().st_size > 10_000:
            if progress_cb:
                progress_cb("download", 10, "命中已下載 Bilibili 影片快取")
            meta = self.probe(source)
            return AcquiredMedia(meta, str(cached_mp4), from_cache=True)

        if cancel_ev is not None and cancel_ev.is_set():
            raise JobCanceledError("下載已取消")

        if progress_cb:
            progress_cb("download", 3, "免登入模式下載 Bilibili 影片中")

        h = resolution[:-1] if resolution.endswith("p") else "480"
        out_tmpl = str(output_dir / f"{stem}.%(ext)s")

        def run_dl(
            fmt_str: str,
            cookie_file: Optional[str] = None,
            browser_name: Optional[str] = None,
        ) -> Dict[str, Any]:
            if cancel_ev is not None and cancel_ev.is_set():
                raise JobCanceledError("下載已取消")
            opts: Dict[str, Any] = {
                "outtmpl": out_tmpl,
                "format": fmt_str,
                "merge_output_format": "mp4",
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "ignoreerrors": False,
                "retries": 3,
                "fragment_retries": 3,
                "socket_timeout": 20,
                "http_chunk_size": 2 * 1024 * 1024,
                "progress_hooks": [make_ytdlp_progress_hook(progress_cb, cancel_ev)],
            }
            if cookie_file:
                opts["cookiefile"] = cookie_file
            if browser_name:
                opts["cookiesfrombrowser"] = (browser_name,)
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    return ydl.extract_info(resolved, download=True)
            except JobCanceledError:
                raise
            except Exception as e:
                raise classify_ytdlp_error(str(e), used_auth=bool(cookie_file or browser_name)) from e

        info: Optional[Dict[str, Any]] = None
        last_err: Optional[Exception] = None
        for fmt_str in (
            f"bestvideo[height<={h}]+bestaudio/best[height<={h}]/best",
            "bestvideo[height<=360]+bestaudio/bestvideo+bestaudio/best",
            "best[height<=360]/best",
        ):
            cleanup_partial_downloads(output_dir, stem)
            try:
                info = retry_with_backoff(lambda f=fmt_str: run_dl(f), max_attempts=2)
                break
            except JobCanceledError:
                cleanup_partial_downloads(output_dir, stem)
                raise
            except (AuthRequiredError, AccessDeniedError, FormatUnavailableError) as e:
                last_err = e
                continue

        if info is None and isinstance(last_err, (AuthRequiredError, AccessDeniedError)):
            auth_status = self.vault.get_site_status("bilibili")
            if auth_status["configured"] and auth_status["status"] not in ("expired", "auth_failed"):
                if progress_cb:
                    progress_cb("download", 6, "使用已授權的 Bilibili 工作階段重試")
                cleanup_partial_downloads(output_dir, stem)
                try:
                    fmt_default = f"bestvideo[height<={h}]+bestaudio/best[height<={h}]/best"
                    if auth_status["auth_type"] == "cookies_txt":
                        secret = self.vault.get_secret("bilibili")
                        with temporary_cookie_file(secret) as ck_path:
                            info = run_dl(fmt_default, cookie_file=ck_path)
                    elif auth_status["auth_type"] == "browser" and auth_status["browser_name"]:
                        info = run_dl(fmt_default, browser_name=auth_status["browser_name"])
                    self.vault.clear_auth_failed("bilibili")
                except JobCanceledError:
                    cleanup_partial_downloads(output_dir, stem)
                    raise
                except SessionExpiredError as se:
                    self.vault.mark_auth_failed("bilibili", str(se))
                    raise
            else:
                raise last_err
        elif info is None and last_err is not None:
            raise last_err

        cleanup_partial_downloads(output_dir, stem)
        matches = [p for p in output_dir.glob(f"{stem}.*") if p.suffix.lower() in (".mp4", ".mkv", ".webm", ".flv")]
        if not matches:
            raise UnavailableError(f"Bilibili 下載完成但找不到影片檔案: {stem}")
        final_path = cached_mp4 if cached_mp4.exists() else matches[0]
        try:
            probed = probe_video(str(final_path))
        except Exception as pe:
            final_path.unlink(missing_ok=True)
            raise UnavailableError(f"下載的 Bilibili 影片損壞或無法解碼: {pe}") from pe

        info = info or {}
        meta = MediaMetadata(
            source_type="bilibili",
            source_uri=source,
            canonical_id=f"bilibili:{bvid}",
            title=info.get("title") or stem,
            duration=float(info.get("duration") or probed.duration or 0.0),
            width=int(info.get("width") or probed.width or 0),
            height=int(info.get("height") or probed.height or 0),
            uploader=info.get("uploader"),
            thumbnail_url=info.get("thumbnail"),
        )
        return AcquiredMedia(meta, str(final_path), from_cache=False)

    def check_auth_status(self) -> Dict[str, Any]:
        st = self.vault.get_site_status("bilibili")
        if not st["configured"]:
            st["status"] = "cookie_free_ready"
            st["notes"] = "公開影片使用官方 Web API 取得資訊與免登入串流；僅 1080p+ 高畫質或會員內容需 SESSDATA。"
        else:
            st["notes"] = "已設定獨立的 Bilibili 工作階段備援（與 YouTube 憑證完全隔離）。"
        return st
