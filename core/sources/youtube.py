"""
YouTube source adapter: cookie-free oEmbed + multi-client yt-dlp cascade,
with optional encrypted Vault / browser session fallback.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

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
from utils.logger import logger


YOUTUBE_RE = re.compile(
    r"(?:youtube\.com/(?:watch\?.*v=|shorts/|embed/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})"
)


_SUB_LANG_PREFS = ("zh-Hant", "zh-TW", "zh-Hans", "zh-CN", "zh", "ja", "en", "ko")


def extract_youtube_id(url: str) -> Optional[str]:
    m = YOUTUBE_RE.search(url)
    return m.group(1) if m else None


class YouTubeAdapter(SourceAdapter):
    site_name = "youtube"

    def __init__(self, vault: Optional[CredentialVault] = None) -> None:
        self.vault = vault or CredentialVault()

    def can_handle(self, source: str) -> bool:
        low = source.lower()
        return ("youtube.com" in low or "youtu.be" in low) and source.startswith(("http://", "https://"))

    def _probe_oembed(self, url: str, vid: str) -> Optional[MediaMetadata]:
        try:
            oembed_url = f"https://www.youtube.com/oembed?url={urllib.parse.quote(url, safe='')}&format=json"
            req = urllib.request.Request(oembed_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return MediaMetadata(
                source_type="youtube",
                source_uri=url,
                canonical_id=f"youtube:{vid}",
                title=data.get("title") or f"YouTube {vid}",
                uploader=data.get("author_name"),
                thumbnail_url=data.get("thumbnail_url"),
            )
        except Exception:
            return None

    def probe(self, source: str) -> MediaMetadata:
        vid = extract_youtube_id(source) or source
        meta = self._probe_oembed(source, vid)
        if meta is not None:
            return meta

        # Fallback to cookie-free yt-dlp extract_info
        opts: Dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(source, download=False)
            return MediaMetadata(
                source_type="youtube",
                source_uri=source,
                canonical_id=f"youtube:{info.get('id') or vid}",
                title=info.get("title") or f"YouTube {vid}",
                duration=float(info.get("duration") or 0.0),
                width=int(info.get("width") or 0),
                height=int(info.get("height") or 0),
                fps=float(info.get("fps") or 0.0),
                uploader=info.get("uploader"),
                thumbnail_url=info.get("thumbnail"),
            )
        except Exception as e:
            raise classify_ytdlp_error(str(e), used_auth=False) from e

    def test_access(self, source: str) -> MediaMetadata:
        """Verify actual YouTube stream resolution via yt-dlp (not just oEmbed)."""
        vid = extract_youtube_id(source) or source
        last_err: Optional[Exception] = None
        for prof in (None, ["android_vr"]):
            opts: Dict[str, Any] = {
                "quiet": True,
                "no_warnings": True,
                "skip_download": True,
                "noplaylist": True,
                "socket_timeout": 12,
                "js_runtimes": {"node": {}},
                "remote_components": ["ejs:github"],
            }
            if prof:
                opts["extractor_args"] = {"youtube": {"player_client": prof}}
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(source, download=False)
                fmts = (info or {}).get("formats") or []
                if not fmts:
                    raise FormatUnavailableError("無法取得任何可下載串流格式")
                return MediaMetadata(
                    source_type="youtube",
                    source_uri=source,
                    canonical_id=f"youtube:{info.get('id') or vid}",
                    title=info.get("title") or f"YouTube {vid}",
                    duration=float(info.get("duration") or 0.0),
                    width=int(info.get("width") or 0),
                    height=int(info.get("height") or 0),
                    fps=float(info.get("fps") or 0.0),
                    uploader=info.get("uploader"),
                    thumbnail_url=info.get("thumbnail"),
                )
            except Exception as e:
                err = classify_ytdlp_error(str(e), used_auth=False)
                last_err = err
                if isinstance(err, (AuthRequiredError, AccessDeniedError, FormatUnavailableError)):
                    continue
                raise err from e
        assert last_err is not None
        raise last_err

    def _build_opts(
        self,
        out_tmpl: str,
        resolution: str,
        client_profile: Optional[List[str]] = None,
        cookie_file: Optional[str] = None,
        browser_name: Optional[str] = None,
        prefer_mp4_sort: bool = True,
        fmt_override: Optional[str] = None,
        progress_cb: ProgressCallback = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        h = resolution[:-1] if resolution.endswith("p") else "480"
        opts: Dict[str, Any] = {
            "outtmpl": out_tmpl,
            "format": fmt_override or f"bestvideo[height<={h}]+bestaudio/best[height<={h}]/best",
            "merge_output_format": "mp4",
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "ignoreerrors": False,
            "retries": 3,
            "fragment_retries": 3,
            "extractor_retries": 3,
            "socket_timeout": 20,
            "writesubtitles": False,
            "writeautomaticsub": False,
            "js_runtimes": {"node": {}},
            "remote_components": ["ejs:github"],
            "progress_hooks": [make_ytdlp_progress_hook(progress_cb, cancel_ev)],
        }
        if prefer_mp4_sort:
            opts["format_sort"] = ["res", "ext:mp4:m4a", "br"]
        if client_profile:
            opts["extractor_args"] = {"youtube": {"player_client": client_profile}}
        if cookie_file:
            opts["cookiefile"] = cookie_file
        if browser_name:
            opts["cookiesfrombrowser"] = (browser_name,)
        return opts

    def _find_best_sub(self, output_dir: Path, stem: str) -> tuple[Optional[str], Optional[str]]:
        subs = sorted(output_dir.glob(f"{stem}*.vtt"))
        if not subs:
            return None, None
        for lang_pref in _SUB_LANG_PREFS:
            for p in subs:
                if f".{lang_pref}." in p.name:
                    return p.read_text(encoding="utf-8", errors="replace"), lang_pref
        p0 = subs[0]
        parts = p0.name.split(".")
        lang = parts[-2] if len(parts) >= 3 else "unknown"
        return p0.read_text(encoding="utf-8", errors="replace"), lang

    def subtitles_for_file(self, source, path, local_text=None, local_lang=None):
        text, lang = self._find_best_sub(path.parent, path.stem)
        if text:
            return text, lang
        if local_text:
            return local_text, local_lang
        return self._try_fetch_subtitles(source, path.parent, path.stem)

    def _try_fetch_subtitles(
        self,
        source: str,
        output_dir: Path,
        stem: str,
        info: Optional[Dict[str, Any]] = None,
        cookie_file: Optional[str] = None,
        browser_name: Optional[str] = None,
    ) -> tuple[Optional[str], Optional[str]]:
        """Best-effort single-track official VTT subtitle fetch; never fails video download."""
        cached_txt, cached_lang = self._find_best_sub(output_dir, stem)
        if cached_txt:
            return cached_txt, cached_lang

        try:
            if info is None:
                opts: Dict[str, Any] = {
                    "quiet": True,
                    "no_warnings": True,
                    "skip_download": True,
                    "noplaylist": True,
                    "socket_timeout": 6,
                    "js_runtimes": {"node": {}},
                    "remote_components": ["ejs:github"],
                }
                if cookie_file:
                    opts["cookiefile"] = cookie_file
                if browser_name:
                    opts["cookiesfrombrowser"] = (browser_name,)
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(source, download=False)

            subs = (info or {}).get("subtitles") or {}
            if not subs:
                return None, None

            chosen = next((l for l in _SUB_LANG_PREFS if l in subs), next(iter(subs), None))
            if not chosen:
                return None, None

            fmts = subs.get(chosen) or []
            vtt_url = next(
                (f.get("url") for f in fmts if f.get("ext") == "vtt" and f.get("url")),
                fmts[0].get("url") if fmts else None,
            )
            if not vtt_url:
                return None, None

            req = urllib.request.Request(vtt_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")

            if len(raw_text.strip()) < 20:
                return None, None

            out_vtt = output_dir / f"{stem}.{chosen}.vtt"
            out_vtt.write_text(raw_text, encoding="utf-8")
            return raw_text, chosen
        except Exception as e:
            logger.debug(f"[YouTube] Optional subtitle fetch skipped for {stem}: {e}")
            return None, None

    def _download_attempt(
        self,
        source: str,
        out_tmpl: str,
        resolution: str,
        client_profile: Optional[List[str]] = None,
        cookie_file: Optional[str] = None,
        browser_name: Optional[str] = None,
        prefer_mp4_sort: bool = True,
        fmt_override: Optional[str] = None,
        progress_cb: ProgressCallback = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        if cancel_ev is not None and cancel_ev.is_set():
            raise JobCanceledError("下載已取消")
        opts = self._build_opts(
            out_tmpl,
            resolution,
            client_profile=client_profile,
            cookie_file=cookie_file,
            browser_name=browser_name,
            prefer_mp4_sort=prefer_mp4_sort,
            fmt_override=fmt_override,
            progress_cb=progress_cb,
            cancel_ev=cancel_ev,
        )
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                return ydl.extract_info(source, download=True)
        except JobCanceledError:
            raise
        except Exception as e:
            raise classify_ytdlp_error(str(e), used_auth=bool(cookie_file or browser_name)) from e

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
        vid = extract_youtube_id(source) or f"yt_{abs(hash(source)) % 1000000}"
        stem = f"youtube_{vid}"
        cached_mp4 = output_dir / f"{stem}.mp4"

        if cached_mp4.exists() and cached_mp4.stat().st_size > 10_000:
            if progress_cb:
                progress_cb("download", 10, "命中已下載影片快取")
            meta = self.probe(source)
            sub_txt, sub_lang = self._find_best_sub(output_dir, stem)
            if not sub_txt:
                sub_txt, sub_lang = self._try_fetch_subtitles(source, output_dir, stem)
            return AcquiredMedia(meta, str(cached_mp4), sub_txt, sub_lang, from_cache=True)

        if cancel_ev is not None and cancel_ev.is_set():
            raise JobCanceledError("下載已取消")

        if progress_cb:
            progress_cb("download", 3, "免登入模式下載 YouTube 影片中")

        h = resolution[:-1] if resolution.endswith("p") else "480"
        out_tmpl = str(output_dir / f"{stem}.%(ext)s")
        info: Optional[Dict[str, Any]] = None
        last_recoverable_err: Optional[Exception] = None

        # Step 1: Cookie-free multi-client & format-fallback cascade
        strategies = (
            (None, None, True),
            (None, None, False),
            (["android_vr"], f"best[height<={h}]/bestvideo[height<={h}]+bestaudio/best", False),
            (["web_safari"], f"best[height<={h}]/best", False),
            (["tv"], f"best[height<={h}]/best", False),
        )
        for profile, fmt_ov, mp4_sort in strategies:
            if cancel_ev is not None and cancel_ev.is_set():
                cleanup_partial_downloads(output_dir, stem)
                raise JobCanceledError("下載已取消")
            cleanup_partial_downloads(output_dir, stem)
            try:
                info = retry_with_backoff(
                    lambda prof=profile, fo=fmt_ov, ms=mp4_sort: self._download_attempt(
                        source,
                        out_tmpl,
                        resolution,
                        client_profile=prof,
                        prefer_mp4_sort=ms,
                        fmt_override=fo,
                        progress_cb=progress_cb,
                        cancel_ev=cancel_ev,
                    ),
                    max_attempts=2,
                )
                break
            except JobCanceledError:
                cleanup_partial_downloads(output_dir, stem)
                raise
            except (AuthRequiredError, AccessDeniedError, FormatUnavailableError) as e:
                last_recoverable_err = e
                logger.info(f"[YouTube] Strategy profile={profile} sort={mp4_sort} failed ({type(e).__name__}), trying next...")
                continue

        # Step 2: Optional Vault auth fallback if all cookie-free strategies hit auth/403/format limits
        if info is None and last_recoverable_err is not None:
            auth_status = self.vault.get_site_status("youtube")
            if auth_status["configured"] and auth_status["status"] not in ("expired", "auth_failed"):
                if progress_cb:
                    progress_cb("download", 6, "使用已授權的 YouTube 工作階段重試")
                cleanup_partial_downloads(output_dir, stem)
                try:
                    if auth_status["auth_type"] == "cookies_txt":
                        secret = self.vault.get_secret("youtube")
                        with temporary_cookie_file(secret) as ck_path:
                            info = self._download_attempt(
                                source, out_tmpl, resolution,
                                cookie_file=ck_path, progress_cb=progress_cb, cancel_ev=cancel_ev,
                            )
                    elif auth_status["auth_type"] == "browser" and auth_status["browser_name"]:
                        info = self._download_attempt(
                            source, out_tmpl, resolution,
                            browser_name=auth_status["browser_name"], progress_cb=progress_cb, cancel_ev=cancel_ev,
                        )
                    self.vault.clear_auth_failed("youtube")
                except JobCanceledError:
                    cleanup_partial_downloads(output_dir, stem)
                    raise
                except SessionExpiredError as se:
                    self.vault.mark_auth_failed("youtube", str(se))
                    raise
            else:
                raise last_recoverable_err

        cleanup_partial_downloads(output_dir, stem)
        if not cached_mp4.exists():
            matches = [p for p in output_dir.glob(f"{stem}.*") if p.suffix.lower() in (".mp4", ".mkv", ".webm")]
            if not matches:
                raise UnavailableError(f"YouTube 下載完成但找不到有效影片檔案: {stem}")
            final_path = matches[0]
        else:
            final_path = cached_mp4

        try:
            probed = probe_video(str(final_path))
        except Exception as pe:
            final_path.unlink(missing_ok=True)
            raise UnavailableError(f"下載的影片檔案損壞或無法解碼: {pe}") from pe

        info = info or {}
        meta = MediaMetadata(
            source_type="youtube",
            source_uri=source,
            canonical_id=f"youtube:{info.get('id') or vid}",
            title=info.get("title") or stem,
            duration=float(info.get("duration") or probed.duration or 0.0),
            width=int(info.get("width") or probed.width or 0),
            height=int(info.get("height") or probed.height or 0),
            fps=float(info.get("fps") or probed.fps or 0.0),
            uploader=info.get("uploader"),
            thumbnail_url=info.get("thumbnail"),
        )
        sub_txt, sub_lang = self._try_fetch_subtitles(source, output_dir, stem, info=info)
        return AcquiredMedia(meta, str(final_path), sub_txt, sub_lang, from_cache=False)

    def check_auth_status(self) -> Dict[str, Any]:
        st = self.vault.get_site_status("youtube")
        if not st["configured"]:
            st["status"] = "cookie_free_ready"
            st["notes"] = "預設使用免 Cookie 多客戶端策略與官方 oEmbed；僅年齡限制或人機驗證影片需登入工作階段。"
        else:
            st["notes"] = "已設定選用授權備援；一般公開影片仍優先使用免 Cookie 路徑。"
        return st
