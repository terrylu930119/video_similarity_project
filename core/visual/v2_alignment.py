"""
Local temporal alignment (Smith-Waterman with multi-slope transitions) and score calibration.

Detects full duplicates, speed-changed videos (0.5x - 2.0x), short clip excerpts,
and partial mashups while suppressing false positives on unrelated videos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numba import njit

_HFLIP_4X4_IDX = np.array([3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12], dtype=np.int64)


@dataclass
class MatchedSegment:
    ref_start: float
    ref_end: float
    target_start: float
    target_end: float
    duration: float
    confidence: float
    speed_ratio: float
    _n_frames: int = 0
    _r_indices: Optional[List[int]] = None
    _t_indices: Optional[List[int]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ref_start": round(self.ref_start, 2),
            "ref_end": round(self.ref_end, 2),
            "target_start": round(self.target_start, 2),
            "target_end": round(self.target_end, 2),
            "duration": round(self.duration, 2),
            "confidence": round(self.confidence, 4),
            "speed_ratio": round(self.speed_ratio, 3),
        }


def calibrate_cosine(raw_sim: float, low_floor: float = 0.45, high_ceil: float = 0.96) -> float:
    """
    Map raw cosine similarity [low_floor, high_ceil] -> [0.0, 1.0] smoothly
    so unrelated baseline noise maps near 0 while true matches span 0.60 - 1.00.
    """
    if raw_sim <= low_floor:
        return 0.0
    normed = (raw_sim - low_floor) / max(1e-6, high_ceil - low_floor)
    normed = float(np.clip(normed, 0.0, 1.0))
    return float(np.clip(normed ** 0.72, 0.0, 1.0))


@njit(cache=True, nogil=True)
def _alignment_tables(reward: np.ndarray, gap_penalty: float):
    """Preserve float64 transition comparisons and float32 storage, including tie order."""
    t1, t2 = reward.shape
    # DP table (T1+1, T2+1)
    H = np.zeros((t1 + 1, t2 + 1), dtype=np.float32)
    # Backpointer codes: 0=stop, 1=(i-1,j-1), 2=(i-1,j), 3=(i,j-1), 4=(i-2,j-1), 5=(i-1,j-2)
    B = np.zeros((t1 + 1, t2 + 1), dtype=np.int8)

    for i in range(1, t1 + 1):
        r_row = reward[i - 1]
        for j in range(1, t2 + 1):
            r = np.float64(r_row[j - 1])
            best_v = 0.0
            best_b = 0

            v1 = np.float64(H[i - 1, j - 1]) + r
            if v1 > best_v:
                best_v, best_b = v1, 1

            v2 = np.float64(H[i - 1, j]) - gap_penalty
            if v2 > best_v:
                best_v, best_b = v2, 2

            v3 = np.float64(H[i, j - 1]) - gap_penalty
            if v3 > best_v:
                best_v, best_b = v3, 3

            if i >= 2:
                v4 = np.float64(H[i - 2, j - 1]) + r - 0.04
                if v4 > best_v:
                    best_v, best_b = v4, 4
            if j >= 2:
                v5 = np.float64(H[i - 1, j - 2]) + r - 0.04
                if v5 > best_v:
                    best_v, best_b = v5, 5

            H[i, j] = best_v
            B[i, j] = best_b

    return H, B


def align_similarity_matrix(
    sim_matrix: np.ndarray,
    ts_ref: np.ndarray,
    ts_tgt: np.ndarray,
    sim_floor: float = 0.52,
    high_ceil: float = 0.96,
    gap_penalty: float = 0.14,
    min_match_frames: int = 4,
    max_segments: int = 5,
    embs_ref: Optional[np.ndarray] = None,
    embs_tgt: Optional[np.ndarray] = None,
    patch_ref: Optional[np.ndarray] = None,
    patch_tgt: Optional[np.ndarray] = None,
    motion_ref: Optional[np.ndarray] = None,
    motion_tgt: Optional[np.ndarray] = None,
    frame_motion_ref: Optional[np.ndarray] = None,
    frame_motion_tgt: Optional[np.ndarray] = None,
    rgb_ref: Optional[np.ndarray] = None,
    rgb_tgt: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Run local Smith-Waterman alignment on a (T1, T2) cosine similarity matrix.
    Supports speed changes via (1,1), (2,1), (1,2) steps, extracts top non-overlapping segments,
    and runs spatial-patch / temporal-motion verification on candidate segments.
    """
    t1, t2 = sim_matrix.shape
    if t1 == 0 or t2 == 0:
        return {
            "visual_score": 0.0,
            "clip_score": 0.0,
            "best_segment_confidence": 0.0,
            "matched_duration_sec": 0.0,
            "has_verified_segment": False,
            "verification_flags": [],
            "coverage_ref": 0.0,
            "coverage_target": 0.0,
            "speed_ratio": 1.0,
            "lag_seconds": 0.0,
            "matched_segments": [],
        }

    # Effective frame-level match reward
    reward = sim_matrix - sim_floor

    H, B = _alignment_tables(reward, gap_penalty)

    # Extract top non-overlapping local segments
    used_ref = np.zeros(t1, dtype=bool)
    used_tgt = np.zeros(t2, dtype=bool)
    segments: List[MatchedSegment] = []

    # Candidate peaks sorted descending
    if H.max() <= 0.25:
        flat_order = ()
    else:
        flat_order = np.argsort(H, axis=None)[::-1]
    for flat_idx in flat_order:
        if len(segments) >= max_segments or used_ref.all() or used_tgt.all():
            break
        pi, pj = divmod(int(flat_idx), t2 + 1)
        if pi == 0 or pj == 0 or H[pi, pj] <= 0.25:
            break
        if used_ref[pi - 1] or used_tgt[pj - 1]:
            continue

        path: List[Tuple[int, int]] = []
        ci, cj = pi, pj
        while ci > 0 and cj > 0 and B[ci, cj] != 0:
            if used_ref[ci - 1] or used_tgt[cj - 1]:
                break
            b = int(B[ci, cj])
            if b in (1, 4, 5):
                path.append((ci - 1, cj - 1))
            if b == 1:
                ci -= 1
                cj -= 1
            elif b == 2:
                ci -= 1
            elif b == 3:
                cj -= 1
            elif b == 4:
                ci -= 2
                cj -= 1
            elif b == 5:
                ci -= 1
                cj -= 2

        if not path:
            continue
        path.reverse()
        r_indices = [p[0] for p in path]
        t_indices = [p[1] for p in path]
        sims = [float(sim_matrix[ri, tj]) for ri, tj in path]
        mean_raw = float(np.mean(sims))
        if len(path) < min_match_frames:
            if not (len(path) >= 3 and mean_raw >= sim_floor + 0.06):
                continue
        if mean_raw < sim_floor:
            continue

        for ri in range(min(r_indices), max(r_indices) + 1):
            used_ref[ri] = True
        for tj in range(min(t_indices), max(t_indices) + 1):
            used_tgt[tj] = True

        r_start = float(ts_ref[r_indices[0]])
        r_end = float(ts_ref[r_indices[-1]])
        t_start = float(ts_tgt[t_indices[0]])
        t_end = float(ts_tgt[t_indices[-1]])
        r_dur = max(0.5, r_end - r_start)
        t_dur = max(0.5, t_end - t_start)
        speed_ratio = float(np.clip(r_dur / t_dur, 0.25, 4.0))
        conf = calibrate_cosine(mean_raw, low_floor=sim_floor, high_ceil=high_ceil)

        segments.append(
            MatchedSegment(
                ref_start=r_start,
                ref_end=r_end,
                target_start=t_start,
                target_end=t_end,
                duration=max(r_dur, t_dur),
                confidence=conf,
                speed_ratio=speed_ratio,
                _n_frames=len(path),
                _r_indices=r_indices,
                _t_indices=t_indices,
            )
        )

    verification_flags: List[str] = []
    if segments and (patch_ref is not None or motion_ref is not None):
        segments, verification_flags = _verify_segments(
            segments,
            embs_ref=embs_ref, embs_tgt=embs_tgt,
            patch_ref=patch_ref, patch_tgt=patch_tgt,
            motion_ref=motion_ref, motion_tgt=motion_tgt,
            frame_motion_ref=frame_motion_ref, frame_motion_tgt=frame_motion_tgt,
            rgb_ref=rgb_ref, rgb_tgt=rgb_tgt,
        )

    if not segments:
        # Fallback: check max frame-level similarity lightly (for ultra-short <1.5s overlaps)
        best_raw = float(np.max(sim_matrix))
        fallback_score = calibrate_cosine(best_raw, low_floor=sim_floor, high_ceil=high_ceil) * 0.35
        if verification_flags:
            fallback_score *= 0.15
        return {
            "visual_score": float(round(fallback_score, 4)),
            "clip_score": float(round(fallback_score, 4)),
            "best_segment_confidence": 0.0,
            "matched_duration_sec": 0.0,
            "has_verified_segment": False,
            "verification_flags": verification_flags,
            "coverage_ref": 0.0,
            "coverage_target": 0.0,
            "speed_ratio": 1.0,
            "lag_seconds": 0.0,
            "matched_segments": [],
        }

    # Sort segments chronologically by ref_start
    segments.sort(key=lambda s: s.ref_start)
    # Recompute coverage from surviving verified segments
    used_ref_v = np.zeros(t1, dtype=bool)
    used_tgt_v = np.zeros(t2, dtype=bool)
    for s in segments:
        if s._r_indices:
            used_ref_v[min(s._r_indices) : max(s._r_indices) + 1] = True
        if s._t_indices:
            used_tgt_v[min(s._t_indices) : max(s._t_indices) + 1] = True
    cov_ref = float(np.sum(used_ref_v) / max(1, t1))
    cov_tgt = float(np.sum(used_tgt_v) / max(1, t2))
    max_cov = max(cov_ref, cov_tgt)

    # Best clip confidence & duration-weighted confidence
    total_dur = sum(s.duration for s in segments)
    weighted_conf = sum(s.confidence * s.duration for s in segments) / max(1e-6, total_dur)
    clip_score = max(s.confidence for s in segments)

    # Global visual score rewards high confidence + high containment/coverage
    visual_score = float(np.clip(weighted_conf * (0.55 + 0.45 * min(1.0, max_cov / 0.85)), 0.0, 1.0))

    has_verified_seg = (not verification_flags) and any(
        (s.duration >= 2.5 and s._n_frames >= 3 and s.confidence >= 0.70)
        or (s.duration >= 10.0 and s.confidence >= 0.55)
        for s in segments
    )

    primary = max(segments, key=lambda s: s.duration * s.confidence)
    return {
        "visual_score": round(visual_score, 4),
        "clip_score": round(float(clip_score), 4),
        "best_segment_confidence": round(float(clip_score), 4),
        "matched_duration_sec": round(float(total_dur), 2),
        "has_verified_segment": bool(has_verified_seg),
        "verification_flags": verification_flags,
        "coverage_ref": round(cov_ref, 4),
        "coverage_target": round(cov_tgt, 4),
        "speed_ratio": round(primary.speed_ratio, 3),
        "lag_seconds": round(primary.ref_start - primary.target_start, 2),
        "matched_segments": [s.to_dict() for s in segments],
    }


def _consec_cos(embs: Optional[np.ndarray], indices: List[int]) -> float:
    if embs is None or len(indices) < 2:
        return 0.0
    lo, hi = min(indices), max(indices)
    sub = embs[lo : hi + 1]
    if len(sub) < 2:
        return 0.0
    return float(np.mean(np.sum(sub[:-1] * sub[1:], axis=1)))


def _verify_segments(
    segments: List[MatchedSegment],
    embs_ref: Optional[np.ndarray] = None,
    embs_tgt: Optional[np.ndarray] = None,
    patch_ref: Optional[np.ndarray] = None,
    patch_tgt: Optional[np.ndarray] = None,
    motion_ref: Optional[np.ndarray] = None,
    motion_tgt: Optional[np.ndarray] = None,
    frame_motion_ref: Optional[np.ndarray] = None,
    frame_motion_tgt: Optional[np.ndarray] = None,
    rgb_ref: Optional[np.ndarray] = None,
    rgb_tgt: Optional[np.ndarray] = None,
) -> Tuple[List[MatchedSegment], List[str]]:
    """Reject static-composition FPs and static-background different-foreground FPs."""
    kept: List[MatchedSegment] = []
    flags: List[str] = []

    has_patch = (
        patch_ref is not None and patch_tgt is not None
        and patch_ref.ndim == 3 and patch_tgt.ndim == 3
        and len(patch_ref) > 0 and len(patch_tgt) > 0
        and patch_ref.shape[1] == 16 and patch_tgt.shape[1] == 16
    )
    has_mot = (
        motion_ref is not None and motion_tgt is not None
        and frame_motion_ref is not None and frame_motion_tgt is not None
        and len(motion_ref) > 0 and len(motion_tgt) > 0
    )

    for seg in segments:
        r_idx = seg._r_indices or []
        t_idx = seg._t_indices or []
        if not r_idx or not t_idx:
            kept.append(seg)
            continue

        step = max(1, len(r_idx) // 20)
        ri_s = np.asarray(r_idx[::step], dtype=np.int64)
        tj_s = np.asarray(t_idx[::step], dtype=np.int64)

        cc_r = _consec_cos(embs_ref, r_idx)
        cc_t = _consec_cos(embs_tgt, t_idx)
        mot_r = float(np.mean(frame_motion_ref[ri_s])) if (frame_motion_ref is not None and len(frame_motion_ref) > 0) else 0.0
        mot_t = float(np.mean(frame_motion_tgt[tj_s])) if (frame_motion_tgt is not None and len(frame_motion_tgt) > 0) else 0.0

        patch_mean = 1.0
        patch_p20 = 1.0
        norm_patch_mean = 1.0
        norm_patch_p20 = 1.0
        is_flipped = False
        if has_patch:
            p1 = patch_ref[ri_s].astype(np.float32)  # (K, 16, C)
            p2 = patch_tgt[tj_s].astype(np.float32)
            cell_norm = np.sum(p1 * p2, axis=-1)              # (K, 16)
            cell_flip = np.sum(p1 * p2[:, _HFLIP_4X4_IDX, :], axis=-1)
            per_cell_norm = np.mean(cell_norm, axis=0)
            norm_patch_mean = float(np.mean(per_cell_norm))
            norm_patch_p20 = float(np.percentile(per_cell_norm, 20))
            mean_flip = float(np.mean(cell_flip))
            if mean_flip > norm_patch_mean + 0.03:
                per_cell = np.mean(cell_flip, axis=0)
                patch_mean = float(np.mean(per_cell))
                patch_p20 = float(np.percentile(per_cell, 20))
                is_flipped = True
            else:
                patch_mean = norm_patch_mean
                patch_p20 = norm_patch_p20

        # Check A1: Static scene false positive (similar_static_no_overlap vs true_static_duplicate)
        if cc_r > 0.985 and cc_t > 0.985 and rgb_ref is not None and rgb_tgt is not None:
            # Uniform backgrounds dominate semantic embeddings. Check the spatial
            # variation that remains after removing the mean colour (including mirrors).
            x = rgb_ref[ri_s].astype(np.float32)
            y = rgb_tgt[tj_s].astype(np.float32)
            if max(x.std(0).mean(), y.std(0).mean()) < 2.0:
                x -= x.mean((1, 2), keepdims=True)
                y -= y.mean((1, 2), keepdims=True)
                rms = min(np.sqrt(np.mean((x - candidate)**2)) for candidate in (y, y[:, :, ::-1]))
                scale = max(1.0, np.sqrt(np.mean(x*x)), np.sqrt(np.mean(y*y)))
                if rms < 3 and scale > 6:
                    kept.append(seg)
                    continue
                if rms > 0.65 * scale and patch_mean < 0.96:
                    flags.append("static_layout_mismatch")
                    continue

        if cc_r > 0.985 and cc_t > 0.985 and max(mot_r, mot_t) < 0.8:
            if patch_p20 < 0.85 or patch_mean < 0.93:
                flags.append("static_patch_reject")
                continue

        # Check A2: Static background with different moving foreground (same_bg_diff_action)
        if has_mot and min(cc_r, cc_t) > 0.93 and mot_r >= 0.8 and mot_t >= 0.8:
            m1 = motion_ref[ri_s].reshape(len(ri_s), 64)
            m2_arr = motion_tgt[tj_s][:, :, ::-1] if is_flipped else motion_tgt[tj_s]
            m2 = m2_arr.reshape(len(tj_s), 64)
            mot_corr = float(np.mean(np.sum(m1 * m2, axis=1)))
            if mot_corr < 0.32 and (patch_p20 < 0.90 or mot_corr < 0.20):
                flags.append("static_bg_motion_mismatch")
                continue

        kept.append(seg)

    return kept, sorted(set(flags))


def compute_spatial_chamfer_matrix(
    patch1: np.ndarray,
    patch2: np.ndarray,
    top_k: int = 10,
    symmetric: bool = True,
    chunk_size: int = 64,
) -> np.ndarray:
    """
    Compute (T1, T2) spatial Chamfer similarity over 4x4 patch grids (T, 16, C)
    for crop / PiP / heavy spatial edit resilience.
    """
    t1, p1_n, c = patch1.shape
    t2, p2_n, _ = patch2.shape
    if t1 == 0 or t2 == 0:
        return np.zeros((t1, t2), dtype=np.float32)

    # Keep the same regional dot products and symmetric top-k reduction on either device.
    if t1 * t2 >= 1024:
        import torch
        from utils.gpu_utils import gpu_manager
        device = gpu_manager.get_device()
        if device.type == "cuda":
            try:
                return _cuda_chamfer(patch1, patch2, top_k, symmetric, chunk_size, device)
            except torch.cuda.OutOfMemoryError:
                pass  # bounded CPU tiles below
    a = patch1.astype(np.float32)
    b = patch2.astype(np.float32)
    out = np.empty((t1, t2), dtype=np.float32)
    k = min(top_k, p1_n, p2_n)

    for i0 in range(0, t1, chunk_size):
        ac = a[i0 : i0 + chunk_size]  # (B1, P1, C)
        for j0 in range(0, t2, chunk_size):
            bc = b[j0 : j0 + chunk_size]  # (B2, P2, C)
            # (B1, P1, C) x (B2, P2, C) -> (B1, B2, P1, P2)
            sim = (ac.reshape(-1, c) @ bc.reshape(-1, c).T).reshape(len(ac), p1_n, len(bc), p2_n).transpose(0, 2, 1, 3)
            r2t = np.sort(sim.max(axis=3), axis=2)[:, :, -k:].mean(axis=2)
            t2r = np.sort(sim.max(axis=2), axis=2)[:, :, -k:].mean(axis=2)
            if symmetric:
                out[i0 : i0 + len(ac), j0 : j0 + len(bc)] = 0.5 * (r2t + t2r)
            else:
                out[i0 : i0 + len(ac), j0 : j0 + len(bc)] = np.maximum(r2t, t2r)
    return out

def _cuda_chamfer(patch1, patch2, top_k, symmetric, chunk_size, device):
    import torch

    a, b = [torch.as_tensor(p, device=device, dtype=torch.float32) for p in (patch1, patch2)]
    k = min(top_k, a.size(1), b.size(1))
    out = a.new_empty((len(a), len(b)))
    for i, x in enumerate(a.split(chunk_size)):
        for j, y in enumerate(b.split(chunk_size)):
            sim = (x.flatten(0, 1) @ y.flatten(0, 1).T).view(len(x), x.size(1), len(y), y.size(1))
            forward = sim.amax(3).topk(k, dim=1).values.mean(1)
            reverse = sim.amax(1).topk(k, dim=2).values.mean(2)
            tile = (forward + reverse) * 0.5 if symmetric else torch.maximum(forward, reverse)
            r, c = i * chunk_size, j * chunk_size
            out[r:r+len(x), c:c+len(y)] = tile
    return out.cpu().numpy()
