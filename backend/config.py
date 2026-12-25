"""
Centralized configuration and local storage paths for V2 backend.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "model"
LOCAL_DATA_DIR = Path(os.environ.get("VSS_DATA_DIR") or (PROJECT_ROOT / ".local_data"))
DB_PATH = LOCAL_DATA_DIR / "app.db"
CACHE_DIR = LOCAL_DATA_DIR / "feature_cache"
DOWNLOADS_DIR = LOCAL_DATA_DIR / "downloads"
UPLOADS_DIR = LOCAL_DATA_DIR / "uploads"
THUMBNAILS_DIR = LOCAL_DATA_DIR / "thumbnails"
VAULT_DIR = LOCAL_DATA_DIR / "vault"

DEFAULT_SETTINGS: Dict[str, object] = {
    "resolution": "480p",             # "360p" | "480p" | "720p" | "1080p"
    "match_threshold": 60.0,          # 0 - 100
    "weights": {"visual": 0.45, "audio": 0.30, "text": 0.25},
    "whisper_model": "small",
    "sample_fps": None,               # null = adaptive
}


def ensure_local_dirs() -> None:
    for d in (LOCAL_DATA_DIR, CACHE_DIR, DOWNLOADS_DIR, UPLOADS_DIR, THUMBNAILS_DIR, VAULT_DIR):
        d.mkdir(parents=True, exist_ok=True)
