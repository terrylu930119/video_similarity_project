"""
Calibrated multimodal fusion and match-type classification.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


DEFAULT_WEIGHTS = {"visual": 0.45, "audio": 0.30, "text": 0.25}


def classify_match(
    overall: float,
    visual: float,
    audio: float,
    text: float,
    cov_ref: float,
    cov_tgt: float,
    audio_available: bool,
    text_meaningful: bool,
    has_verified_segment: bool = False,
    match_threshold: float = 0.60,
    text_relation: Optional[str] = None,
    text_v41_matching: bool = True,
) -> str:
    if overall < match_threshold:
        return "different"
    max_cov = max(cov_ref, cov_tgt)
    min_cov = min(cov_ref, cov_tgt)

    if (visual >= 0.70 or has_verified_segment) and audio_available and audio < 0.35:
        return "visual_match_only"
    if audio_available and audio >= 0.72 and visual < 0.40 and not has_verified_segment:
        return "audio_match_only"
    text_can_match = (not text_v41_matching) or (text_relation in ("verbatim_overlap", "cross_lingual_match"))
    text_thr = 0.62 if text_v41_matching else 0.70
    if text_meaningful and text_can_match and text >= text_thr and visual < 0.45 and (not audio_available or audio < 0.45) and not has_verified_segment:
        return "text_match_only"
    if visual >= 0.90 and (not audio_available or audio >= 0.80) and min_cov >= 0.80:
        return "exact_duplicate"
    if min_cov < 0.65 and max_cov >= 0.70:
        return "clip_match"
    if max_cov < 0.70:
        return "partial_overlap"
    return "near_duplicate"


def fuse_modalities(
    visual_res: Dict[str, Any],
    audio_res: Dict[str, Any],
    text_res: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
    text_v41_matching: bool = True,
    match_threshold: float = 0.60,
) -> Dict[str, Any]:
    w = dict(weights or DEFAULT_WEIGHTS)
    v = float(visual_res.get("visual_score", 0.0))
    a_raw = audio_res.get("audio_score")
    a = float(a_raw) if a_raw is not None else 0.0
    t_raw = text_res.get("text_score")
    t = float(t_raw) if t_raw is not None else 0.0

    audio_ok = bool(audio_res.get("audio_available", True))
    text_ok = bool(text_res.get("text_meaningful", False)) and (t_raw is not None)

    if not audio_ok:
        w["audio"] = 0.0
    if not text_ok:
        w["text"] = 0.0

    total_w = w["visual"] + w["audio"] + w["text"]
    if total_w <= 1e-9:
        w = {"visual": 1.0, "audio": 0.0, "text": 0.0}
    else:
        w = {k: round(val / total_w, 4) for k, val in w.items()}

    base = w["visual"] * v + w["audio"] * a + w["text"] * (t if text_ok else 0.0)

    # Strong single-modality evidence (visual, audio, or independent text match)
    text_rel = text_res.get("text_relation")
    text_allows_boost = (not text_v41_matching) or (text_rel in ("verbatim_overlap", "cross_lingual_match"))
    text_segs = text_res.get("text_segments") or []
    text_seg_dur = sum(float(s.get("duration", 0.0)) for s in text_segs)
    lex_score = float(text_res.get("lexical_score", 0.0))
    overall = base
    if v >= 0.84:
        overall = max(overall, 0.80 * v + 0.20 * base)
    if audio_ok and a >= 0.72:
        overall = max(overall, 0.80 * a + 0.20 * base)
    if text_ok and text_allows_boost:
        if text_v41_matching:
            if (
                (text_rel == "verbatim_overlap" and (t >= 0.65 or (text_seg_dur >= 8.0 and lex_score >= 0.25)))
                or (text_rel == "cross_lingual_match" and t >= 0.68)
            ):
                overall = max(overall, max(0.64, 0.82 * t + 0.18 * base))
        elif t >= 0.75:
            overall = max(overall, 0.80 * t + 0.20 * base)

    # Problem B: Verified visual segment protection against re-dubbed audio & low global coverage
    has_verified_seg = bool(visual_res.get("has_verified_segment", False))
    clip_score = float(visual_res.get("clip_score", 0.0))
    matched_dur = float(visual_res.get("matched_duration_sec", 0.0))
    if has_verified_seg:
        if clip_score >= 0.70 and matched_dur >= 2.5:
            overall = max(overall, max(0.62, 0.78 * clip_score))
        elif matched_dur >= 10.0 and clip_score >= 0.55:
            overall = max(overall, max(0.62, 0.85 * max(v, clip_score)))

    # Corroborated Audio + Text evidence
    if audio_ok and text_ok and text_allows_boost and a >= 0.58 and t >= 0.78:
        overall = max(overall, 0.55 * a + 0.45 * t)

    overall = float(np.clip(overall, 0.0, 1.0))
    cov_ref = float(visual_res.get("coverage_ref", 0.0))
    cov_tgt = float(visual_res.get("coverage_target", 0.0))
    lag_sec = float(visual_res.get("lag_seconds", 0.0))
    segments = visual_res.get("matched_segments", [])

    # Audio-driven timeline fallback for AMVs / re-cut videos sharing the same song
    audio_segs = audio_res.get("audio_segments") or []
    # Prefer the higher-frequency audio clock for a single shared excerpt
    # only when both modalities overlap on both sides. Preserve separate edits.
    def overlaps(x, y, side):
        start, end = side + "_start", side + "_end"
        shared = min(x[end], y[end]) - max(x[start], y[start])
        return shared > 0.5 * min(x[end] - x[start], y[end] - y[start])

    use_audio_clock = (
        len(segments) == len(audio_segs) == 1 and a >= 0.60
        and max(audio_res.get("audio_coverage_ref", 0), audio_res.get("audio_coverage_target", 0)) >= 0.85
        and (min(cov_ref, cov_tgt) < 0.80
             or (a >= 0.80 and abs(audio_segs[0].get("speed_ratio", 1.0) - 1) > 0.05))
        and all(overlaps(segments[0], audio_segs[0], side) for side in ("ref", "target"))
    )
    if (not segments or v < 0.35 or use_audio_clock) and audio_ok and a >= 0.55 and audio_segs:
        segments = audio_segs
        cov_ref = float(audio_res.get("audio_coverage_ref", cov_ref))
        cov_tgt = float(audio_res.get("audio_coverage_target", cov_tgt))
        lag_sec = float(audio_res.get("audio_lag_seconds", lag_sec))
    elif (not segments) and text_ok and text_allows_boost and t >= 0.60 and (text_res.get("text_segments") or []):
        segments = text_res["text_segments"]
        cov_ref = float(text_res.get("text_coverage_ref", cov_ref))
        cov_tgt = float(text_res.get("text_coverage_target", cov_tgt))

    speed_ratio = float(visual_res.get("speed_ratio", 1.0))
    if segments and segments is not visual_res.get("matched_segments"):
        primary = max(segments, key=lambda seg: seg["duration"] * seg["confidence"])
        lag_sec = primary["ref_start"] - primary["target_start"]
        speed_ratio = primary.get("speed_ratio", 1.0)
        matched_dur = sum(seg["duration"] for seg in segments)

    match_type = classify_match(
        overall, v, a, t if text_ok else 0.0,
        cov_ref, cov_tgt, audio_ok, text_ok,
        has_verified_segment=has_verified_seg,
        match_threshold=match_threshold,
        text_relation=text_rel,
        text_v41_matching=text_v41_matching,
    )

    vis_status = "matched" if (v >= 0.55 or has_verified_seg) else "not_matched"
    if audio_res.get("audio_state") == "error":
        aud_status = "error"
        aud_detail = str(audio_res.get("audio_status") or "音訊分析失敗")
    elif audio_ok:
        aud_status = "matched" if a >= 0.60 else "not_matched"
        aud_detail = "已比對音訊指紋與和聲"
    else:
        aud_status = "unavailable"
        aud_detail = "無有效音軌"
    txt_state = text_res.get("text_state") or ("matched" if (text_ok and t >= 0.60) else "not_matched" if text_ok else "insufficient_data")

    modalities = {
        "visual": {
            "status": vis_status,
            "available": True,
            "score": round(v * 100.0, 2),
            "confidence": round(clip_score, 4),
            "coverage_ref": round(float(visual_res.get("coverage_ref", 0.0)), 4),
            "coverage_target": round(float(visual_res.get("coverage_target", 0.0)), 4),
            "matched_segments": visual_res.get("matched_segments", []),
            "detail": "幾何驗證通過" if visual_res.get("geometry_verified") else ("片段通過靜態/運動檢查" if has_verified_seg else "全域特徵比對"),
        },
        "audio": {
            "status": aud_status,
            "available": audio_ok,
            "score": round(a * 100.0, 2) if audio_ok else None,
            "confidence": round(a, 4) if audio_ok else 0.0,
            "coverage_ref": round(float(audio_res.get("audio_coverage_ref", 0.0)), 4),
            "coverage_target": round(float(audio_res.get("audio_coverage_target", 0.0)), 4),
            "matched_segments": audio_segs,
            "detail": aud_detail,
        },
        "text": {
            "status": txt_state,
            "available": text_ok,
            "score": round(t * 100.0, 2) if text_ok else None,
            "confidence": round(t, 4) if text_ok else 0.0,
            "relation": text_rel,
            "semantic_score": text_res.get("semantic_score", 0.0),
            "lexical_score": text_res.get("lexical_score", 0.0),
            "coverage_ref": round(float(text_res.get("text_coverage_ref", 0.0)), 4),
            "coverage_target": round(float(text_res.get("text_coverage_target", 0.0)), 4),
            "matched_segments": text_res.get("text_segments", []),
            "detail": text_res.get("text_status", ""),
        },
    }

    return {
        "overall_score": round(overall * 100.0, 2),
        "visual_score": round(v * 100.0, 2),
        "audio_score": round(a * 100.0, 2) if audio_ok else 0.0,
        "text_score": round(t * 100.0, 2) if text_ok else 0.0,
        "weights_used": w,
        "match_type": match_type,
        "has_verified_segment": has_verified_seg,
        "geometry_verified": bool(visual_res.get("geometry_verified", False)),
        "best_segment_confidence": round(clip_score, 4),
        "matched_duration_sec": round(matched_dur, 2),
        "verification_flags": list(visual_res.get("verification_flags") or []),
        "coverage_ref": round(cov_ref, 4),
        "coverage_target": round(cov_tgt, 4),
        "speed_ratio": speed_ratio,
        "lag_seconds": round(lag_sec, 2),
        "matched_segments": segments,
        "text_meaningful": text_ok,
        "text_status": text_res.get("text_status", ""),
        "audio_available": audio_ok,
        "modalities": modalities,
    }
