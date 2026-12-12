"""
Content-addressed persistent feature cache (.npz).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from filelock import FileLock
from zipfile import BadZipFile
from functools import lru_cache


PIPELINE_VERSION = "v4.2"
APP_VERSION = "4.2.0"


def file_sha256_fast(path: str, chunk_bytes: int = 1 << 20) -> str:
    """Full content digest. Sampling missed edits and even tails of 1–2 MiB files."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def legacy_local_id(path: Path) -> str:
    """V4.1 lookup hint only. Never assume that matching samples imply equality."""
    block = 1 << 20
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as stream:
        stream_offsets = (0, size // 2, size - block) if size > 2 * block else (0,)
        for offset in stream_offsets:
            stream.seek(offset)
            digest.update(stream.read(block))
    return "local:" + digest.hexdigest()[:24]


@lru_cache(maxsize=512)
def _digest_for_revision(path: str, inode: int, size: int, modified_ns: int, changed_ns: int) -> str:
    return file_sha256_fast(path)


def feature_digest(path: str) -> str:
    """Reuse a full digest within this process while the same file revision is present."""
    p = Path(path).resolve()
    stat = p.stat()
    return _digest_for_revision(str(p), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


class FeatureCache:
    """Manages atomic .npz feature bundles keyed by media hash + config."""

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
        try:
            stamp = p.stat().st_mtime_ns
        except FileNotFoundError:
            return None
        try:
            with np.load(p, allow_pickle=False) as data:
                meta = json.loads(str(data["meta_json"]))
                keys = ("rgb_grid", "visual_embs", "visual_ts", "video_desc", "fp", "fp_ts", "patch_embs",
                        "motion_grids", "frame_motion", "chroma", "chroma_ts", "text_embs")
                out = {key: data[key] for key in keys}
                if not out["text_embs"].size:
                    out["text_embs"] = None
                out["meta"] = meta
            return out
        except (ValueError, KeyError, OSError, EOFError, BadZipFile):
            # A corrupt entry must not block all subsequent writes for this key.
            with FileLock(str(p) + ".lock"):
                if p.exists() and p.stat().st_mtime_ns == stamp:
                    p.unlink(missing_ok=True)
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
                # Deflate repeated/static frames, store high-entropy embeddings directly.
                patches = patch_embs.reshape(len(patch_embs), -1) if len(patch_embs) else None
                repetitive = patches is not None and len(patches) > 1 and (
                    np.mean(patches[1:, ::64] == patches[:-1, ::64]) > 0.25
                )
                write = np.savez_compressed if repetitive else np.savez
                write(
                    tmp,
                    meta_json=np.array(meta_json),
                    visual_embs=feat["visual_embs"],
                    visual_ts=feat["visual_ts"],
                    video_desc=feat["video_desc"],
                    patch_embs=patch_embs,
                    rgb_grid=feat.get("rgb_grid", np.empty((0, 16, 16, 3), np.uint8)),
                    motion_grids=motion_grids,
                    frame_motion=frame_motion,
                    fp=feat["fp"],
                    fp_ts=feat["fp_ts"],
                    chroma=chroma,
                    chroma_ts=chroma_ts,
                    text_embs=text_embs,
                )
                os.replace(tmp, p)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
        return p

    def total_size_mb(self) -> float:
        total = 0
        for p in self.cache_dir.glob("*.npz"):
            try:
                total += p.stat().st_size
            except FileNotFoundError:
                continue
        return round(total / (1024 ** 2), 2)

    def clear(self) -> int:
        count = 0
        for p in self.cache_dir.glob("*.npz"):
            if p.name.endswith(".tmp.npz"):
                continue
            with FileLock(str(p) + ".lock"):
                if p.exists():
                    p.unlink()
                    count += 1
        return count
