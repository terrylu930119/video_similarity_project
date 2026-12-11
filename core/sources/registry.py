"""
Source adapter registry routing local files and platform URLs to the appropriate adapter.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Dict, List, Optional

from backend.services.credential_vault import CredentialVault
from core.sources.base import (
    AcquiredMedia,
    MediaMetadata,
    ProgressCallback,
    SourceAdapter,
    UnavailableError,
)
from core.sources.bilibili import BilibiliAdapter
from core.sources.generic import GenericAdapter
from core.sources.local import LocalFileAdapter
from core.sources.youtube import YouTubeAdapter


class SourceRegistry:
    def __init__(self, vault: Optional[CredentialVault] = None) -> None:
        self.vault = vault or CredentialVault()
        self.adapters: List[SourceAdapter] = [
            LocalFileAdapter(),
            YouTubeAdapter(self.vault),
            BilibiliAdapter(self.vault),
            GenericAdapter(),
        ]

    def resolve(self, source: str) -> SourceAdapter:
        s = source.strip()
        for adapter in self.adapters:
            if adapter.can_handle(s):
                return adapter
        raise UnavailableError(f"不支援的影片來源格式: {source}")

    def probe(self, source: str) -> MediaMetadata:
        return self.resolve(source).probe(source)

    def test_access(self, source: str) -> MediaMetadata:
        return self.resolve(source).test_access(source)

    def acquire(
        self,
        source: str,
        output_dir: Path,
        *,
        resolution: str = "480p",
        progress_cb: ProgressCallback = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> AcquiredMedia:
        return self.resolve(source).acquire(
            source, output_dir, resolution=resolution, progress_cb=progress_cb, cancel_ev=cancel_ev
        )

    def all_auth_statuses(self) -> List[Dict[str, object]]:
        return [a.check_auth_status() for a in self.adapters if a.site_name != "generic"]
