"""
Base classes, data models, and typed exceptions for resilient video source adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Optional


class SourceError(Exception):
    """Base error for source probing and acquisition."""
    code: str = "source_error"
    recoverable: bool = False

    def __init__(self, message: str, *, code: Optional[str] = None, recoverable: Optional[bool] = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if recoverable is not None:
            self.recoverable = recoverable


class AuthRequiredError(SourceError):
    code = "auth_required"
    recoverable = True


class SessionExpiredError(SourceError):
    code = "session_expired"
    recoverable = True


class RateLimitError(SourceError):
    code = "rate_limited"
    recoverable = True


class GeoBlockedError(SourceError):
    code = "geo_blocked"
    recoverable = False


class UnavailableError(SourceError):
    code = "unavailable"
    recoverable = False


class NetworkError(SourceError):
    code = "network_error"
    recoverable = True


class AccessDeniedError(SourceError):
    code = "access_denied"
    recoverable = True


class FormatUnavailableError(SourceError):
    code = "format_unavailable"
    recoverable = True


@dataclass
class MediaMetadata:
    source_type: str        # "local" | "youtube" | "bilibili" | "generic"
    source_uri: str
    canonical_id: str
    title: str
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    uploader: Optional[str] = None
    thumbnail_url: Optional[str] = None
    requires_auth: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AcquiredMedia:
    metadata: MediaMetadata
    file_path: str
    subtitle_text: Optional[str] = None
    subtitle_lang: Optional[str] = None
    from_cache: bool = False


ProgressCallback = Optional[Callable[[str, int, str], None]]


class SourceAdapter(ABC):
    site_name: str = "generic"

    @abstractmethod
    def can_handle(self, source: str) -> bool:
        ...

    @abstractmethod
    def probe(self, source: str) -> MediaMetadata:
        ...

    @abstractmethod
    def acquire(
        self,
        source: str,
        output_dir: Path,
        *,
        resolution: str = "480p",
        progress_cb: ProgressCallback = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> AcquiredMedia:
        ...

    def test_access(self, source: str) -> MediaMetadata:
        """Verify actual stream/resource accessibility (beyond lightweight oEmbed metadata)."""
        return self.probe(source)

    def check_auth_status(self) -> Dict[str, Any]:
        return {
            "site": self.site_name,
            "configured": False,
            "auth_type": "none",
            "status": "cookie_free_ready",
            "days_remaining": None,
            "notes": "",
        }
