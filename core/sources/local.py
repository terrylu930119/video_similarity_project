"""
Local file & directory source adapter.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from core.cache import file_sha256_fast
from core.decode import probe_video
from core.sources.base import (
    AcquiredMedia,
    MediaMetadata,
    ProgressCallback,
    SourceAdapter,
    UnavailableError,
)


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".flv", ".ts"}


class LocalFileAdapter(SourceAdapter):
    site_name = "local"

    def can_handle(self, source: str) -> bool:
        s = source.strip()
        if s.startswith(("http://", "https://")):
            return False
        if s.startswith("file://"):
            return True
        return Path(s).exists() or (":\\" in s) or s.startswith(("/", "./", "../"))

    def _resolve_path(self, source: str) -> Path:
        s = source.strip()
        if s.startswith("file://"):
            s = s[7:]
            if os.name == "nt" and s.startswith("/") and len(s) > 2 and s[2] == ":":
                s = s[1:]
        p = Path(s).expanduser().resolve()
        if not p.exists() or not p.is_file():
            raise UnavailableError(f"找不到本機影片檔案: {source}")
        return p

    def probe(self, source: str) -> MediaMetadata:
        p = self._resolve_path(source)
        info = probe_video(str(p))
        sha = file_sha256_fast(str(p))
        return MediaMetadata(
            source_type="local",
            source_uri=str(p),
            canonical_id=f"local:{sha}",
            title=p.stem,
            duration=info.duration,
            width=info.width,
            height=info.height,
            fps=info.fps,
            extra={"sha256": sha, "size_bytes": p.stat().st_size},
        )

    def acquire(
        self,
        source: str,
        output_dir: Path,
        *,
        resolution: str = "480p",
        progress_cb: ProgressCallback = None,
        cancel_ev=None,
    ) -> AcquiredMedia:
        if progress_cb:
            progress_cb("download", 10, "讀取本機影片")
        meta = self.probe(source)
        return AcquiredMedia(
            metadata=meta,
            file_path=meta.source_uri,
            from_cache=True,
        )

    def check_auth_status(self) -> Dict[str, object]:
        return {
            "site": "local",
            "configured": True,
            "auth_type": "none",
            "status": "cookie_free_ready",
            "days_remaining": None,
            "notes": "本機檔案無需登入或網路連線",
        }


def scan_local_directory(dir_path: str, recursive: bool = False) -> List[Path]:
    root = Path(dir_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise UnavailableError(f"找不到資料夾: {dir_path}")
    it = root.rglob("*") if recursive else root.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
