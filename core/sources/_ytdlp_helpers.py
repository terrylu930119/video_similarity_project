"""
Shared yt-dlp error classification, backoff, and temporary cookie file helper.
"""

from __future__ import annotations

import os
import random
import re
import tempfile
import threading
import time
import urllib.error
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, TypeVar

from core.decode import JobCanceledError
from core.sources.base import (
    AccessDeniedError,
    AuthRequiredError,
    FormatUnavailableError,
    GeoBlockedError,
    NetworkError,
    ProgressCallback,
    RateLimitError,
    SessionExpiredError,
    SourceError,
    UnavailableError,
)


T = TypeVar("T")


def classify_ytdlp_error(msg: str, used_auth: bool = False) -> Exception:
    low = msg.lower()
    if any(k in low for k in ("sign in to confirm", "confirm you’re not a bot", "confirm you're not a bot")):
        return AuthRequiredError("網站要求人機/登入驗證（建議切換免登入客戶端或匯入有效瀏覽器工作階段）")
    if any(k in low for k in ("cookies are no longer valid", "login required", "401 unauthorized", "session expired")):
        if used_auth:
            return SessionExpiredError("已儲存的網站登入狀態已失效或過期，請重新授權")
        return AuthRequiredError("此影片需要登入權限才可存取")
    if any(k in low for k in ("age-restricted", "confirm your age", "members-only", "join this channel")):
        return AuthRequiredError("此影片為年齡限制或會員專屬內容，需要登入工作階段")
    if any(k in low for k in ("http error 429", "too many requests", "rate limit")):
        return RateLimitError("請求過於頻繁 (HTTP 429)，請稍後重試")
    if any(k in low for k in ("http error 403", "403: forbidden", "unable to download video data", "the page needs to be reloaded", "signature extraction failed", "nsig")):
        return AccessDeniedError("串流存取遭平台拒絕 (HTTP 403 / 簽章限制)，系統將嘗試切換客戶端或格式；若仍失敗可稍後重試或授權工作階段")
    if any(k in low for k in ("requested format is not available", "no video formats found")):
        return FormatUnavailableError("目前客戶端無法取得指定畫質格式，將嘗試回退格式")
    if any(k in low for k in ("geo", "not available in your country", "blocked in your country")):
        return GeoBlockedError("此影片因地區限制無法存取")
    if any(k in low for k in ("video unavailable", "private video", "has been removed", "404", "does not exist")):
        return UnavailableError("影片不存在、已刪除或設為私人")
    if any(k in low for k in ("timed out", "connection", "name resolution", "getaddrinfo", "network")) or re.search(r"http error 5\d\d", low):
        return NetworkError(f"網路或遠端伺服器異常: {msg[:180]}")
    return UnavailableError(f"無法取得影片: {msg[:200]}")


def classify_http_error(exc: Exception, url: str = "") -> SourceError:
    if isinstance(exc, urllib.error.HTTPError):
        code = int(exc.code)
        if code == 403:
            return AccessDeniedError(f"目標伺服器拒絕存取 (HTTP 403): {url}")
        if code == 401:
            return AuthRequiredError(f"目標伺服器需要驗證 (HTTP 401): {url}")
        if code == 429:
            return RateLimitError(f"請求過於頻繁 (HTTP 429): {url}")
        if code in (404, 410):
            return UnavailableError(f"找不到指定的影片資源 (HTTP {code}): {url}")
        if code >= 500:
            return NetworkError(f"遠端伺服器錯誤 (HTTP {code}): {url}")
        return UnavailableError(f"HTTP 錯誤 ({code}): {url}")
    if isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)):
        return NetworkError(f"網路連線錯誤: {str(exc)[:180]}")
    return UnavailableError(f"無法取得資源: {str(exc)[:180]}")


def make_ytdlp_progress_hook(
    progress_cb: ProgressCallback = None,
    cancel_ev: Optional[threading.Event] = None,
) -> Callable[[Dict[str, Any]], None]:
    last_pct = -1

    def _hook(d: Dict[str, Any]) -> None:
        nonlocal last_pct
        if cancel_ev is not None and cancel_ev.is_set():
            raise JobCanceledError("下載已取消")
        if progress_cb is None:
            return
        status = d.get("status")
        if status == "downloading":
            total = float(d.get("total_bytes") or d.get("total_bytes_estimate") or 0.0)
            downloaded = float(d.get("downloaded_bytes") or 0.0)
            if total > 0:
                frac = min(1.0, max(0.0, downloaded / total))
                pct = 3 + int(round(frac * 15))  # Map 0..100% download -> 3..18% overall
                if pct != last_pct:
                    last_pct = pct
                    progress_cb("download", pct, f"下載影片中 ({int(frac * 100)}%)")
        elif status == "finished":
            progress_cb("download", 18, "下載完成，正在驗證封裝")

    return _hook


def cleanup_partial_downloads(output_dir: Path, stem: str) -> None:
    """Remove leftover .part/.ytdl/.temp and unmerged .f<id>.* fragments for a stem."""
    for p in output_dir.glob(f"{stem}*"):
        try:
            name = p.name
            if p.suffix.lower() in (".part", ".ytdl", ".temp") or ".f" in name and p.suffix.lower() in (".mp4", ".m4a", ".webm", ".mkv"):
                if p.name != f"{stem}.mp4" and p.name != f"{stem}.webm" and p.name != f"{stem}.mkv":
                    p.unlink(missing_ok=True)
        except Exception:
            pass


def retry_with_backoff(fn: Callable[[], T], max_attempts: int = 3, base_delay: float = 1.0) -> T:
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except (RateLimitError, NetworkError) as exc:
            last_exc = exc
            if attempt + 1 >= max_attempts:
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0.0, 0.5)
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


@contextmanager
def temporary_cookie_file(cookie_text: Optional[str]) -> Iterator[Optional[str]]:
    """Materialize decrypted cookie text into a restricted temp file and wipe on exit."""
    if not cookie_text:
        yield None
        return
    fd, tmp_path = tempfile.mkstemp(prefix="vsim_ck_", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(cookie_text)
        yield tmp_path
    finally:
        try:
            p = Path(tmp_path)
            if p.exists():
                p.write_bytes(b"\x00" * min(4096, p.stat().st_size))
                p.unlink()
        except Exception:
            pass


def check_chromium_app_bound_risk(browser_name: str) -> Optional[str]:
    """
    On Windows, Chromium browsers (Chrome/Edge/Brave v127+) use App-Bound Encryption
    which blocks external cookie DB decryption without running as SYSTEM.
    Firefox does not use App-Bound Encryption.
    """
    if os.name == "nt" and browser_name.lower() in ("chrome", "edge", "brave", "opera", "vivaldi"):
        return (
            f"Windows 上的新版 {browser_name.title()} 啟用了 App-Bound Encryption，"
            "可能阻止外部程式讀取本機 Cookie 資料庫。建議改用 Firefox 工作階段或直接匯入 cookies.txt。"
        )
    return None
