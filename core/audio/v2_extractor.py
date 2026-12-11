"""
V2.1 Audio Feature Extractor & Full-Resolution FFT + Chroma Alignment Engine.

Combines:
1. 10 Hz continuous L2-normalized log-mel band-energy-difference features
   with exact full-resolution FFT lag cross-correlation (zero decimation loss).
2. 2 Hz zero-mean L2-normalized Chroma STFT for music/AMV/EQ robustness.
3. Block-average-pooled Smith-Waterman fallback for speed-changed audio (0.5x - 2.0x).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from core.visual.v2_alignment import MatchedSegment, align_similarity_matrix, calibrate_cosine


def extract_band_fingerprint(audio_16k: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 10 Hz continuous L2-normalized 32-band log-mel energy difference features.
    Returns (fp_vecs (T, 32) float32, timestamps (T,) float32).
    """
    if audio_16k is None or audio_16k.size < 16000:
        return np.empty((0, 32), dtype=np.float32), np.empty((0,), dtype=np.float32)

    if float(np.max(np.abs(audio_16k))) < 1e-4:
        return np.empty((0, 32), dtype=np.float32), np.empty((0,), dtype=np.float32)

    import librosa

    sr = 16000
    hop = 1600  # 10 Hz (0.1s per frame)
    n_fft = 2048
    mel = librosa.feature.melspectrogram(
        y=audio_16k, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=33, fmin=120, fmax=6000
    )
    log_mel = np.log1p(mel * 100.0)  # (33, T)
    if log_mel.shape[1] < 3:
        return np.empty((0, 32), dtype=np.float32), np.empty((0,), dtype=np.float32)

    freq_diff = log_mel[1:, :] - log_mel[:-1, :]        # (32, T)
    tf_diff = (freq_diff[:, 1:] - freq_diff[:, :-1]).T.astype(np.float32)  # (T-1, 32)
    norms = np.linalg.norm(tf_diff, axis=1, keepdims=True)
    vecs = tf_diff / np.maximum(norms, 1e-6)

    ts = (np.arange(vecs.shape[0], dtype=np.float32) + 1.0) * (hop / sr)
    return vecs, ts


def extract_chroma_features(audio_16k: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 2 Hz zero-mean L2-normalized 12-bin Chroma STFT features for music matching.
    Returns (chroma (T2, 12) float32, timestamps (T2,) float32).
    """
    if audio_16k is None or audio_16k.size < 16000:
        return np.empty((0, 12), dtype=np.float32), np.empty((0,), dtype=np.float32)

    if float(np.max(np.abs(audio_16k))) < 1e-4:
        return np.empty((0, 12), dtype=np.float32), np.empty((0,), dtype=np.float32)

    import librosa

    sr = 16000
    hop = 8000  # 2 Hz (0.5s per frame)
    n_fft = 4096
    chroma = librosa.feature.chroma_stft(y=audio_16k, sr=sr, n_fft=n_fft, hop_length=hop).T.astype(np.float32)
    if chroma.shape[0] < 3:
        return np.empty((0, 12), dtype=np.float32), np.empty((0,), dtype=np.float32)

    chroma = chroma - chroma.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    chroma = chroma / np.maximum(norms, 1e-6)

    ts = (np.arange(chroma.shape[0], dtype=np.float32) + 0.5) * (hop / sr)
    return chroma, ts


def extract_pann_windowed(
    audio_32k: Optional[np.ndarray],
    window_sec: float = 2.0,
    hop_sec: float = 1.0,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Kept as lightweight stub for cache schema compatibility."""
    return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.float32)


def _fft_lag_align(
    A: np.ndarray,
    B: np.ndarray,
    ts_a: Optional[np.ndarray],
    ts_b: Optional[np.ndarray],
    fps_hz: float,
    win_sec: float,
    seg_floor: float,
    min_seg_sec: float = 2.5,
) -> Dict[str, Any]:
    """Exact full-resolution lag cross-correlation using FFT + +/-1 frame tolerance."""
    t1 = len(A)
    t2 = len(B)
    if t1 < 10 or t2 < 10:
        return {
            "lag_seconds": 0.0,
            "mean_tol": 0.0,
            "best_win": 0.0,
            "coverage_ref": 0.0,
            "coverage_target": 0.0,
            "segments": [],
        }

    n_fft = 1 << (t1 + t2 - 1).bit_length()
    FA = np.fft.rfft(A, n=n_fft, axis=0)
    FB = np.fft.rfft(B, n=n_fft, axis=0)
    corr = np.fft.irfft(np.sum(np.conj(FA) * FB, axis=1), n=n_fft)

    min_ov = min(30, max(10, min(t1, t2) // 2))
    lags = np.arange(-(t1 - min_ov), t2 - min_ov + 1)
    ov = np.minimum(t1, t2 - lags) - np.maximum(0, -lags)
    scores = corr[lags % n_fft] / np.maximum(ov, 1)

    best_lag = int(lags[int(np.argmax(scores))])
    i0 = max(0, -best_lag)
    j0 = max(0, best_lag)
    L = min(t1 - i0, t2 - j0)
    if L < 5:
        return {
            "lag_seconds": 0.0,
            "mean_tol": 0.0,
            "best_win": 0.0,
            "coverage_ref": 0.0,
            "coverage_target": 0.0,
            "segments": [],
        }

    a_seg = A[i0 : i0 + L]
    dots = np.sum(a_seg * B[j0 : j0 + L], axis=1)
    for shift in (-1, 1):
        jj0 = j0 + shift
        if 0 <= jj0 and jj0 + L <= t2:
            dots = np.maximum(dots, np.sum(a_seg * B[jj0 : jj0 + L], axis=1))

    mean_tol = float(np.mean(dots))
    w = max(5, min(L, int(round(win_sec * fps_hz))))
    win_means = np.convolve(dots, np.ones(w, dtype=np.float32) / w, mode="valid")
    best_win = float(np.max(win_means))

    # Extract contiguous matched segments along best_lag
    sm_w = max(3, min(L, int(round(3.0 * fps_hz))))
    smooth = np.convolve(dots, np.ones(sm_w, dtype=np.float32) / sm_w, mode="same")
    mask = (smooth >= seg_floor).copy()

    # Merge short gaps (< 2.0s) inside an active match
    gap_max = max(1, int(round(2.0 * fps_hz)))
    idx_true = np.flatnonzero(mask)
    if len(idx_true) > 1:
        for k in range(len(idx_true) - 1):
            if idx_true[k + 1] - idx_true[k] <= gap_max + 1:
                mask[idx_true[k] : idx_true[k + 1]] = True

    min_frames = max(3, int(round(min_seg_sec * fps_hz)))
    segments: List[MatchedSegment] = []
    matched_frames = 0
    in_seg = False
    s_idx = 0
    for idx in range(L + 1):
        val = bool(mask[idx]) if idx < L else False
        if val and not in_seg:
            in_seg = True
            s_idx = idx
        elif not val and in_seg:
            in_seg = False
            e_idx = idx - 1
            if e_idx - s_idx + 1 >= min_frames:
                matched_frames += e_idx - s_idx + 1
                r_s = float(ts_a[i0 + s_idx]) if ts_a is not None and len(ts_a) > i0 + s_idx else (i0 + s_idx) / fps_hz
                r_e = float(ts_a[i0 + e_idx]) if ts_a is not None and len(ts_a) > i0 + e_idx else (i0 + e_idx) / fps_hz
                t_s = float(ts_b[j0 + s_idx]) if ts_b is not None and len(ts_b) > j0 + s_idx else (j0 + s_idx) / fps_hz
                t_e = float(ts_b[j0 + e_idx]) if ts_b is not None and len(ts_b) > j0 + e_idx else (j0 + e_idx) / fps_hz
                dur = max(0.5, r_e - r_s)
                conf = float(np.clip(np.mean(dots[s_idx : e_idx + 1]), 0.0, 1.0))
                segments.append(
                    MatchedSegment(
                        ref_start=r_s,
                        ref_end=r_e,
                        target_start=t_s,
                        target_end=t_e,
                        duration=dur,
                        confidence=conf,
                        speed_ratio=1.0,
                    )
                )

    segments.sort(key=lambda s: s.duration * s.confidence, reverse=True)
    segments = segments[:5]
    segments.sort(key=lambda s: s.ref_start)

    r0 = float(ts_a[i0]) if ts_a is not None and len(ts_a) > i0 else i0 / fps_hz
    t0 = float(ts_b[j0]) if ts_b is not None and len(ts_b) > j0 else j0 / fps_hz
    lag_sec = round(r0 - t0, 2)

    return {
        "lag_seconds": lag_sec,
        "mean_tol": mean_tol,
        "best_win": best_win,
        "coverage_ref": round(float(matched_frames / max(1, t1)), 4),
        "coverage_target": round(float(matched_frames / max(1, t2)), 4),
        "segments": [s.to_dict() for s in segments],
    }


def _resample_fp_time(
    vecs: np.ndarray, ts: Optional[np.ndarray], speed_ratio: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Time-stretch/compress a 10 Hz fingerprint sequence by speed_ratio for multi-speed FFT."""
    n = len(vecs)
    if n < 10 or abs(speed_ratio - 1.0) < 1e-3:
        return vecs, (ts if ts is not None else np.arange(n, dtype=np.float32) * 0.1)
    new_n = max(10, int(round(n * speed_ratio)))
    x_old = np.linspace(0.0, 1.0, n, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, new_n, dtype=np.float32)
    idx_lo = np.clip(np.floor(x_new * (n - 1)).astype(np.int64), 0, n - 1)
    idx_hi = np.clip(idx_lo + 1, 0, n - 1)
    frac = (x_new * (n - 1) - idx_lo)[:, None]
    out = (1.0 - frac) * vecs[idx_lo] + frac * vecs[idx_hi]
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = (out / np.maximum(norms, 1e-6)).astype(np.float32)
    if ts is not None and len(ts) == n:
        out_ts = np.interp(x_new, x_old, ts).astype(np.float32)
    else:
        out_ts = np.arange(new_n, dtype=np.float32) * (0.1 / speed_ratio)
    return out, out_ts


def _block_pool(
    vecs: np.ndarray, ts: Optional[np.ndarray], max_frames: int = 300
) -> Tuple[np.ndarray, np.ndarray]:
    """Block-average-pool features instead of skipping frames with ::step."""
    n = len(vecs)
    if ts is None or len(ts) != n:
        ts = np.arange(n, dtype=np.float32) * 0.1
    if n <= max_frames or n == 0:
        return vecs, ts
    k = int(np.ceil(n / max_frames))
    m = (n // k) * k
    pooled = vecs[:m].reshape(-1, k, vecs.shape[1]).mean(axis=1)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    pooled = pooled / np.maximum(norms, 1e-6)
    pooled_ts = ts[:m].reshape(-1, k).mean(axis=1)
    return pooled.astype(np.float32), pooled_ts.astype(np.float32)


def compare_audio_features(
    feat1: Dict[str, Any],
    feat2: Dict[str, Any],
    audio_mode: str = "fingerprint",
    pitch_shift_tol: bool = True,
) -> Dict[str, Any]:
    """Compare V2.1 audio continuous fingerprint + chroma features with FFT & SW fallback."""
    fp1, fp_ts1 = feat1.get("fp"), feat1.get("fp_ts")
    fp2, fp_ts2 = feat2.get("fp"), feat2.get("fp_ts")

    has_fp = fp1 is not None and fp2 is not None and len(fp1) >= 10 and len(fp2) >= 10
    if not has_fp:
        return {
            "audio_score": 0.0,
            "audio_available": False,
            "fp_score": 0.0,
            "chroma_score": 0.0,
            "audio_lag_seconds": 0.0,
            "audio_coverage_ref": 0.0,
            "audio_coverage_target": 0.0,
            "audio_segments": [],
        }

    # Stage A: Full-resolution 10 Hz continuous fingerprint FFT lag alignment
    fp_res = _fft_lag_align(fp1, fp2, fp_ts1, fp_ts2, fps_hz=10.0, win_sec=5.0, seg_floor=0.26)
    if fp_res["best_win"] < 0.28 and fp_res["mean_tol"] < 0.22:
        cont_score = 0.0
    else:
        mean_cal = calibrate_cosine(fp_res["mean_tol"], low_floor=0.22, high_ceil=0.60)
        win_cal = calibrate_cosine(fp_res["best_win"], low_floor=0.28, high_ceil=0.72)
        cont_score = float(np.clip(0.55 * win_cal + 0.45 * mean_cal, 0.0, 1.0))

    # Stage B: 2 Hz zero-mean Chroma FFT alignment (music / AMV / EQ / optional +-2 semitone pitch robust)
    ch1, ch_ts1 = feat1.get("chroma"), feat1.get("chroma_ts")
    ch2, ch_ts2 = feat2.get("chroma"), feat2.get("chroma_ts")
    chroma_score = 0.0
    ch_res: Optional[Dict[str, Any]] = None
    if ch1 is not None and ch2 is not None and len(ch1) >= 10 and len(ch2) >= 10:
        ch_res = _fft_lag_align(ch1, ch2, ch_ts1, ch_ts2, fps_hz=2.0, win_sec=8.0, seg_floor=0.58)
        if ch_res["mean_tol"] >= 0.44 and ch_res["best_win"] >= 0.72:
            ch_mean_cal = calibrate_cosine(ch_res["mean_tol"], low_floor=0.44, high_ceil=0.88)
            ch_win_cal = calibrate_cosine(ch_res["best_win"], low_floor=0.72, high_ceil=0.97)
            chroma_score = float(np.clip(0.50 * ch_mean_cal + 0.50 * ch_win_cal, 0.0, 1.0))
        if pitch_shift_tol and chroma_score < 0.72:
            for shift in (-2, -1, 1, 2):
                cand_res = _fft_lag_align(ch1, np.roll(ch2, shift, axis=1), ch_ts1, ch_ts2, fps_hz=2.0, win_sec=8.0, seg_floor=0.58)
                if cand_res["mean_tol"] >= 0.44 and cand_res["best_win"] >= 0.72:
                    cm = calibrate_cosine(cand_res["mean_tol"], low_floor=0.44, high_ceil=0.88)
                    cw = calibrate_cosine(cand_res["best_win"], low_floor=0.72, high_ceil=0.97)
                    cs = float(np.clip(0.50 * cm + 0.50 * cw, 0.0, 1.0))
                    if cs > chroma_score:
                        chroma_score = cs
                        ch_res = cand_res

    audio_score = cont_score
    best_lag = fp_res["lag_seconds"]
    cov_ref = fp_res["coverage_ref"]
    cov_tgt = fp_res["coverage_target"]
    audio_segs = fp_res["segments"]

    if ch_res is not None and chroma_score > 0.0:
        lag_agree = abs(ch_res["lag_seconds"] - fp_res["lag_seconds"]) <= 2.5
        if lag_agree and cont_score >= 0.25:
            audio_score = max(cont_score, 0.45 * cont_score + 0.55 * chroma_score)
            if not audio_segs and ch_res["segments"]:
                audio_segs = ch_res["segments"]
                cov_ref = ch_res["coverage_ref"]
                cov_tgt = ch_res["coverage_target"]
        elif ch_res["mean_tol"] >= 0.60 and ch_res["best_win"] >= 0.90:
            cand = 0.90 * chroma_score
            if cand > audio_score:
                audio_score = cand
                best_lag = ch_res["lag_seconds"]
                cov_ref = ch_res["coverage_ref"]
                cov_tgt = ch_res["coverage_target"]
                audio_segs = ch_res["segments"]

    # Stage B2: Multi-speed FFT alignment (0.75x, 1.25x, 1.50x) when 1.0x FFT was weak
    if cont_score < 0.55 and len(fp1) >= 20 and len(fp2) >= 20:
        for spd in (0.75, 1.25, 1.50):
            fp2_s, fp_ts2_s = _resample_fp_time(fp2, fp_ts2, spd)
            sp_res = _fft_lag_align(fp1, fp2_s, fp_ts1, fp_ts2_s, fps_hz=10.0, win_sec=5.0, seg_floor=0.28)
            if sp_res["best_win"] >= 0.34 and sp_res["mean_tol"] >= 0.25:
                m_cal = calibrate_cosine(sp_res["mean_tol"], low_floor=0.24, high_ceil=0.60)
                w_cal = calibrate_cosine(sp_res["best_win"], low_floor=0.32, high_ceil=0.72)
                sp_score = float(np.clip(0.55 * w_cal + 0.45 * m_cal, 0.0, 1.0))
                if sp_score > audio_score:
                    audio_score = sp_score
                    cont_score = max(cont_score, sp_score)
                    best_lag = sp_res["lag_seconds"]
                    cov_ref = sp_res["coverage_ref"]
                    cov_tgt = sp_res["coverage_target"]
                    audio_segs = sp_res["segments"]

    # Stage C: Speed-change fallback (0.5x - 2.0x) using block-pooled Smith-Waterman
    if audio_score < 0.55:
        p1, pt1 = _block_pool(fp1, fp_ts1, max_frames=300)
        p2, pt2 = _block_pool(fp2, fp_ts2, max_frames=300)
        sim_sw = p1 @ p2.T
        sw_res = align_similarity_matrix(
            sim_sw, pt1, pt2,
            sim_floor=0.55, high_ceil=0.88, gap_penalty=0.14, min_match_frames=10,
        )
        sw_score = float(np.clip(sw_res["visual_score"], 0.0, 1.0))
        if sw_score > audio_score:
            audio_score = sw_score
            best_lag = float(sw_res["lag_seconds"])
            cov_ref = float(sw_res["coverage_ref"])
            cov_tgt = float(sw_res["coverage_target"])
            audio_segs = sw_res["matched_segments"]

    return {
        "audio_score": round(float(np.clip(audio_score, 0.0, 1.0)), 4),
        "audio_available": True,
        "fp_score": round(cont_score, 4),
        "chroma_score": round(chroma_score, 4),
        "audio_lag_seconds": best_lag,
        "audio_coverage_ref": cov_ref,
        "audio_coverage_target": cov_tgt,
        "audio_segments": audio_segs,
    }
