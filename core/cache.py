"""
Content-addressed persistent feature cache (.npz) for V2 pipeline.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from filelock import FileLock


PIPELINE_VERSION = "v4.1"
APP_VERSION = "4.1.0"


def file_sha256_fast(path: str, chunk_bytes: int = 1 << 20) -> str:
    """Fast content fingerprint using file size + head + middle + tail SHA-256."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode("utf-8"))
    with p.open("rb") as f:
        h.update(f.read(chunk_bytes))
        if size > chunk_bytes * 2:
            f.seek(size // 2)
            h.update(f.read(chunk_bytes))
            f.seek(max(0, size - chunk_bytes))
            h.update(f.read(chunk_bytes))
    return h.hexdigest()[:24]


class FeatureCache:
    """Manages compressed .npz feature bundles keyed by media hash + config."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def make_key(self, media_id_or_hash: str, config_tag: str) -> str:
        raw = f"{PIPELINE_VERSION}:{media_id_or_hash}:{config_tag}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]

    def _path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key}.npz"

    def exists(self, key: str) -> bool:
        p = self._path_for(key)
        return p.exists() and p.stat().st_size > 0

    def load(self, key: str) -> Optional[Dict[str, Any]]:
        p = self._path_for(key)
        if not p.exists():
            return None
        try:
            with np.load(p, allow_pickle=False) as data:
                meta = json.loads(str(data["meta_json"]))
                out: Dict[str, Any] = {
                    "meta": meta,
                    "visual_embs": data["visual_embs"],
                    "visual_ts": data["visual_ts"],
                    "video_desc": data["video_desc"],
                    "patch_embs": data["patch_embs"] if "patch_embs" in data else np.empty((0, 16, 384), dtype=np.float16),
                    "motion_grids": data["motion_grids"] if "motion_grids" in data else np.empty((0, 8, 8), dtype=np.float32),
                    "frame_motion": data["frame_motion"] if "frame_motion" in data else np.empty((0,), dtype=np.float32),
                    "fp": data["fp"],
                    "fp_ts": data["fp_ts"],
                    "chroma": data["chroma"] if "chroma" in data else np.empty((0, 12), dtype=np.float32),
                    "chroma_ts": data["chroma_ts"] if "chroma_ts" in data else np.empty((0,), dtype=np.float32),
                    "pann": data["pann"],
                    "pann_ts": data["pann_ts"],
                    "text_embs": data["text_embs"] if "text_embs" in data and data["text_embs"].size > 0 else None,
                }
            return out
        except Exception:
            return None

    def save(self, key: str, feat: Dict[str, Any]) -> Path:
        p = self._path_for(key)
        if p.exists():
            return p
        lock = FileLock(str(p) + ".lock")
        with lock:
            if p.exists():
                return p
            meta_json = json.dumps(feat["meta"], ensure_ascii=False)
            text_embs = feat.get("text_embs")
            if text_embs is None:
                text_embs = np.empty((0, 0), dtype=np.float32)
            chroma = feat.get("chroma")
            if chroma is None:
                chroma = np.empty((0, 12), dtype=np.float32)
            chroma_ts = feat.get("chroma_ts")
            if chroma_ts is None:
                chroma_ts = np.empty((0,), dtype=np.float32)
            patch_embs = feat.get("patch_embs")
            if patch_embs is None:
                patch_embs = np.empty((0, 16, 384), dtype=np.float16)
            motion_grids = feat.get("motion_grids")
            if motion_grids is None:
                motion_grids = np.empty((0, 8, 8), dtype=np.float32)
            frame_motion = feat.get("frame_motion")
            if frame_motion is None:
                frame_motion = np.empty((0,), dtype=np.float32)
            tmp = p.with_suffix(".tmp.npz")
            try:
                np.savez_compressed(
                    tmp,
                    meta_json=np.array(meta_json),
                    visual_embs=feat["visual_embs"],
                    visual_ts=feat["visual_ts"],
                    video_desc=feat["video_desc"],
                    patch_embs=patch_embs,
                    motion_grids=motion_grids,
                    frame_motion=frame_motion,
                    fp=feat["fp"],
                    fp_ts=feat["fp_ts"],
                    chroma=chroma,
                    chroma_ts=chroma_ts,
                    pann=feat["pann"],
                    pann_ts=feat["pann_ts"],
                    text_embs=text_embs,
                )
                os.replace(tmp, p)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
        return p

    def load_text_cache(self, key: str) -> Optional[Dict[str, Any]]:
        p = self.cache_dir / f"{key}.txt.npz"
        if not p.exists():
            return None
        try:
            with np.load(p, allow_pickle=False) as data:
                info = json.loads(str(data["info_json"]))
                embs = data["text_embs"] if "text_embs" in data and data["text_embs"].size > 0 else None
                return {"info": info, "text_embs": embs}
        except Exception:
            return None

    def save_text_cache(self, key: str, info: Dict[str, Any], text_embs: Optional[np.ndarray]) -> Path:
        p = self.cache_dir / f"{key}.txt.npz"
        if p.exists():
            return p
        lock = FileLock(str(p) + ".lock")
        with lock:
            if p.exists():
                return p
            arr = text_embs if text_embs is not None else np.empty((0, 0), dtype=np.float32)
            tmp = p.with_suffix(".txt.tmp.npz")
            try:
                np.savez_compressed(tmp, info_json=np.array(json.dumps(info, ensure_ascii=False)), text_embs=arr)
                os.replace(tmp, p)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
        return p

    def total_size_mb(self) -> float:
        total = sum(p.stat().st_size for p in self.cache_dir.glob("*.npz"))
        return round(total / (1024 ** 2), 2)

    def clear(self) -> int:
        count = 0
        for p in self.cache_dir.glob("*.npz*"):
            try:
                p.unlink()
                count += 1
            except Exception:
                pass
        for p in self.cache_dir.glob("*.tmp.npz"):
            try:
                p.unlink()
                count += 1
            except Exception:
                pass
        return count
