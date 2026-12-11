"""
On-demand 2D local geometric verification (SIFT + Lowe's ratio + RANSAC Homography)
for candidate video segments.

Runs only on candidate/borderline pairs (~20-40ms/pair, 0 MB cache, 0 MB VRAM)
to reject same-scene different-camera false positives (e.g., FIVR CS) while
confirming genuine planar copies (crop, PiP, blur, hflip, FIVR ND/DS).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import av
import cv2
import numpy as np


_SIFT = cv2.SIFT_create(nfeatures=400)
_BF = cv2.BFMatcher(cv2.NORM_L2)


def _grab_frames_at_times(video_path: str, times_sec: List[float], max_side: int = 360) -> List[Optional[np.ndarray]]:
    """Decode grayscale frames nearest to each requested timestamp via fast PyAV seek."""
    out: List[Optional[np.ndarray]] = [None] * len(times_sec)
    if not video_path or not times_sec:
        return out
    try:
        with av.open(video_path) as container:
            v_stream = next((s for s in container.streams if s.type == "video"), None)
            if v_stream is None:
                return out
            v_stream.thread_type = "AUTO"
            tb = float(v_stream.time_base) if v_stream.time_base else (1.0 / 30.0)
            for idx, target_t in enumerate(times_sec):
                seek_t = max(0.0, float(target_t) - 0.5)
                try:
                    container.seek(int(seek_t * av.time_base))
                except Exception:
                    pass
                best_gray = None
                best_dt = 999.0
                for f_cnt, frame in enumerate(container.decode(v_stream)):
                    t = float(frame.pts * tb) if frame.pts is not None else float(target_t)
                    dt = abs(t - float(target_t))
                    if dt < best_dt:
                        best_dt = dt
                        rgb = frame.to_ndarray(format="rgb24")
                        h, w = rgb.shape[:2]
                        if max(h, w) > max_side:
                            sc = max_side / float(max(h, w))
                            rgb = cv2.resize(rgb, (max(16, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_AREA)
                        best_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    if t >= float(target_t) + 0.15 or f_cnt >= 45:
                        break
                out[idx] = best_gray
    except Exception:
        return out
    return out


def _pair_ransac_inliers(g1: np.ndarray, g2: np.ndarray) -> Tuple[int, float, int]:
    """Return (best_inliers, normalized_bbox_area_ratio, min_keypoints) across normal and hflip orientations."""
    kp1, d1 = _SIFT.detectAndCompute(g1, None)
    n1 = len(kp1) if kp1 is not None else 0
    if d1 is None or n1 < 8:
        return 0, 0.0, n1

    h1, w1 = g1.shape[:2]
    area1 = max(1.0, float(h1 * w1))
    best_inl = 0
    best_area = 0.0
    max_n2 = 0

    for flip in (False, True):
        tg2 = cv2.flip(g2, 1) if flip else g2
        kp2, d2 = _SIFT.detectAndCompute(tg2, None)
        n2 = len(kp2) if kp2 is not None else 0
        max_n2 = max(max_n2, n2)
        if d2 is None or n2 < 8:
            continue
        matches = _BF.knnMatch(d1, d2, k=2)
        good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
        if len(good) < 6:
            continue
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
        if mask is None:
            continue
        m_flat = mask.ravel().astype(bool)
        inl = int(np.sum(m_flat))
        if inl > best_inl:
            best_inl = inl
            if inl >= 4:
                in_pts = pts1[m_flat, 0, :]
                dx = float(np.max(in_pts[:, 0]) - np.min(in_pts[:, 0]))
                dy = float(np.max(in_pts[:, 1]) - np.min(in_pts[:, 1]))
                best_area = (dx * dy) / area1
    return best_inl, best_area, min(n1, max_n2)


def verify_segment_geometry(
    path_ref: str,
    path_tgt: str,
    ref_start: float,
    ref_end: float,
    target_start: float,
    target_end: float,
    max_samples: int = 6,
) -> Dict[str, Any]:
    """Verify planar 2D geometric consistency across sampled aligned timestamps of a segment.

    Returns a tri-state `verdict`:
    - "confirmed": sufficient RANSAC planar inliers & spatial coverage.
    - "refuted": high-texture frames (min_median_kp >= 120) with near-zero inliers (max_inliers <= 8).
    - "inconclusive": low-texture / blurred / too few keypoints to confirm or refute.
    """
    if not path_ref or not path_tgt:
        return {
            "verified": False,
            "verdict": "inconclusive",
            "median_inliers": 0.0,
            "max_inliers": 0,
            "min_median_kp": 0.0,
            "hits_18": 0,
            "mean_bbox_ratio": 0.0,
            "inliers": [],
        }

    n_samp = max(2, min(max_samples, int(round(max(ref_end - ref_start, 2.0)))))
    r_times = list(np.linspace(ref_start + 0.1, max(ref_start + 0.1, ref_end - 0.1), n_samp))
    t_times = list(np.linspace(target_start + 0.1, max(target_start + 0.1, target_end - 0.1), n_samp))

    grays_r = _grab_frames_at_times(path_ref, r_times)
    grays_t = _grab_frames_at_times(path_tgt, t_times)

    inliers: List[int] = []
    areas: List[float] = []
    min_kps: List[int] = []
    for g1, g2 in zip(grays_r, grays_t):
        if g1 is None or g2 is None:
            continue
        inl, area, mkp = _pair_ransac_inliers(g1, g2)
        inliers.append(inl)
        min_kps.append(mkp)
        if inl >= 8:
            areas.append(area)

    if not inliers:
        return {
            "verified": False,
            "verdict": "inconclusive",
            "median_inliers": 0.0,
            "max_inliers": 0,
            "min_median_kp": 0.0,
            "hits_18": 0,
            "mean_bbox_ratio": 0.0,
            "inliers": [],
        }

    med_inl = float(np.median(inliers))
    max_inl = int(max(inliers))
    med_kp = float(np.median(min_kps)) if min_kps else 0.0
    hits_18 = sum(1 for x in inliers if x >= 18)
    mean_area = float(np.mean(areas)) if areas else 0.0

    verified = bool(
        (med_inl >= 14.0 and mean_area >= 0.05)
        or (hits_18 >= 2 and mean_area >= 0.05)
        or (max_inl >= 32 and mean_area >= 0.08)
    )
    if verified:
        verdict = "confirmed"
    elif med_kp >= 120.0 and max_inl <= 8:
        verdict = "refuted"
    else:
        verdict = "inconclusive"

    return {
        "verified": verified,
        "verdict": verdict,
        "median_inliers": round(med_inl, 2),
        "max_inliers": max_inl,
        "min_median_kp": round(med_kp, 1),
        "hits_18": hits_18,
        "mean_bbox_ratio": round(mean_area, 4),
        "inliers": inliers,
    }
