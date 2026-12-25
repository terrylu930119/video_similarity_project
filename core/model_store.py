"""Store model weights in project-local directories."""

from __future__ import annotations

import os
from pathlib import Path

from backend.config import MODEL_DIR


HUB_CACHE_DIR = MODEL_DIR / ".cache" / "hub"
# The Hub reads this when it is first imported.
os.environ.setdefault("HF_XET_CACHE", str(MODEL_DIR / ".cache" / "xet"))


def model_snapshot(
    repo_id: str,
    files: tuple[str, ...],
    *,
    local_dir: Path | None = None,
    optional_files: tuple[str, ...] = (),
) -> Path:
    """Download the model files into a project-local directory."""
    local_dir = local_dir if local_dir is not None else MODEL_DIR / repo_id
    missing = [pattern for pattern in files if not any(p.is_file() for p in local_dir.glob(pattern))]
    if missing:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id,
            local_dir=local_dir,
            cache_dir=HUB_CACHE_DIR,
            allow_patterns=[*files, *optional_files],
        )
        missing = [pattern for pattern in missing if not any(p.is_file() for p in local_dir.glob(pattern))]
        if missing:
            raise FileNotFoundError(f"Incomplete model {repo_id} in {local_dir}: {', '.join(missing)}")
    return local_dir
