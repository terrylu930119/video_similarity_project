"""
Shared backend service singletons.
"""

from __future__ import annotations

from backend.config import CACHE_DIR, VAULT_DIR, ensure_local_dirs
from backend.db import db
from backend.services.credential_vault import CredentialVault
from backend.services.job_manager import JobManager
from backend.services.media_service import MediaService
from core.pipeline import VideoSimilarityEngine
from core.sources.registry import SourceRegistry


ensure_local_dirs()
vault = CredentialVault(VAULT_DIR)
registry = SourceRegistry(vault=vault)
media_service = MediaService(db=db, registry=registry)
engine = VideoSimilarityEngine(cache_dir=CACHE_DIR, audio_mode="fingerprint")
job_manager = JobManager(db=db, media_service=media_service, registry=registry, engine=engine)
