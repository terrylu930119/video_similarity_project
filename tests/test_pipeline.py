"""Integration tests for V2 VideoSimilarityEngine and FeatureCache."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.pipeline import VideoSimilarityEngine


def test_v2_engine_identical_clip_and_negative(tmp_path: Path):
    base0 = Path("benchmarks/corpus/base/base_00.mp4")
    base1 = Path("benchmarks/corpus/base/base_01.mp4")
    clip0 = Path("benchmarks/corpus/variants/b0_clip_6_15.mp4")
    if not (base0.exists() and base1.exists() and clip0.exists()):
        pytest.skip("Benchmark corpus not present")

    engine = VideoSimilarityEngine(cache_dir=tmp_path / "cache", audio_mode="fingerprint")

    # Identical
    r_same = engine.compare_files(str(base0), str(base0), mode="fast")
    assert r_same["overall_score"] >= 95.0
    assert r_same["match_type"] == "exact_duplicate"

    # Clip excerpt with temporal localization
    r_clip = engine.compare_files(str(base0), str(clip0), mode="fast")
    assert r_clip["overall_score"] >= 70.0
    assert r_clip["match_type"] in ("clip_match", "near_duplicate", "exact_duplicate")
    assert len(r_clip["matched_segments"]) >= 1
    seg = r_clip["matched_segments"][0]
    assert 3.0 <= seg["ref_start"] <= 9.0
    assert 12.0 <= seg["ref_end"] <= 18.0

    # Unrelated negative
    r_diff = engine.compare_files(str(base0), str(base1), mode="fast")
    assert r_diff["overall_score"] < 55.0
    assert r_diff["match_type"] == "different"

    # Cache hit check
    f_cached = engine.extract_features(str(base0), mode="fast")
    assert f_cached["meta"]["num_frames"] > 0


def test_long_audio_shifted_lag_fft_and_audio_timeline():
    import numpy as np
    from core.audio.v2_extractor import (
        compare_audio_features,
        extract_band_fingerprint,
        extract_chroma_features,
    )
    from core.fusion import fuse_modalities

    sr = 16000
    t = np.linspace(0, 60.0, sr * 60, endpoint=False, dtype=np.float32)
    # Rich harmonic melody with time-varying chord progression
    freqs = 220.0 + 110.0 * np.sin(2 * np.pi * 0.15 * t)
    melody = (
        0.5 * np.sin(2 * np.pi * freqs * t)
        + 0.3 * np.sin(2 * np.pi * 1.5 * freqs * t)
        + 0.2 * np.sin(2 * np.pi * 2.5 * freqs * t)
    ).astype(np.float32)

    # Shift target by 5.1s (non-integer offset that previously broke step-decimation!)
    lead_silence = np.zeros(int(5.1 * sr), dtype=np.float32)
    shifted = np.concatenate([lead_silence, melody[: sr * 55]])

    fp1, fts1 = extract_band_fingerprint(melody)
    ch1, cts1 = extract_chroma_features(melody)
    fp2, fts2 = extract_band_fingerprint(shifted)
    ch2, cts2 = extract_chroma_features(shifted)

    ares = compare_audio_features(
        {"fp": fp1, "fp_ts": fts1, "chroma": ch1, "chroma_ts": cts1},
        {"fp": fp2, "fp_ts": fts2, "chroma": ch2, "chroma_ts": cts2},
    )
    assert ares["audio_available"] is True
    assert ares["audio_score"] >= 0.85
    assert -5.4 <= ares["audio_lag_seconds"] <= -4.8
    assert len(ares["audio_segments"]) >= 1

    fused = fuse_modalities(
        {"visual_score": 0.0, "coverage_ref": 0.0, "coverage_target": 0.0, "matched_segments": []},
        ares,
        {"text_score": 0.0, "text_meaningful": False, "text_status": "快速模式"},
    )
    assert fused["overall_score"] >= 70.0
    assert fused["match_type"] == "audio_match_only"
    assert fused["matched_segments"]
    assert fused["coverage_ref"] > 0.5


def test_cross_lingual_text_matching():
    from core.text.v2_extractor import compare_text_features, extract_text_embeddings

    cn = "熄燈吧 歡迎來到我的暗房 沖洗命運的小屋 屬於各位的底片正在顯影 這一次無名域又要埋葬哪些來賓"
    jp = "明かりを消せよ よく来たな運命を現像する俺の暗室へ それぞれのネガフィルムが現像されていく さて今回無名会が葬るのは誰か"
    unrelated_jp = "今日の東京の天気は晴れで、美味しいラーメンを食べに行きました。"

    e_cn = extract_text_embeddings(cn)
    e_jp = extract_text_embeddings(jp)
    e_neg = extract_text_embeddings(unrelated_jp)
    assert e_cn is not None and e_jp is not None and e_neg is not None

    pos = compare_text_features(
        {"transcript": cn, "lang": "zh", "meaningful": True, "embs": e_cn},
        {"transcript": jp, "lang": "ja", "meaningful": True, "embs": e_jp},
    )
    assert pos["text_meaningful"] is True
    assert "跨語言" in pos["text_status"]
    assert pos["text_score"] >= 0.75

    neg = compare_text_features(
        {"transcript": cn, "lang": "zh", "meaningful": True, "embs": e_cn},
        {"transcript": unrelated_jp, "lang": "ja", "meaningful": True, "embs": e_neg},
    )
    assert neg["text_score"] < 0.45


def test_v3_static_and_motion_verification():
    import numpy as np
    from core.visual.v2_alignment import align_similarity_matrix

    rng = np.random.default_rng(42)
    t = 12
    # Identical static video (16 patches identical, zero motion) -> MUST PASS
    p_base = rng.normal(size=(1, 16, 384)).astype(np.float32)
    p_base /= np.linalg.norm(p_base, axis=-1, keepdims=True)
    p_static_a = np.repeat(p_base, t, axis=0)
    p_static_b = p_static_a.copy()
    e_base = rng.normal(size=(1, 768)).astype(np.float32)
    e_base /= np.linalg.norm(e_base, axis=-1, keepdims=True)
    e_static = np.repeat(e_base, t, axis=0)
    mot_zero = np.zeros((t, 8, 8), dtype=np.float32)
    fmot_zero = np.zeros((t,), dtype=np.float32)
    ts = np.arange(t, dtype=np.float32)

    res_true_static = align_similarity_matrix(
        e_static @ e_static.T, ts, ts,
        embs_ref=e_static, embs_tgt=e_static,
        patch_ref=p_static_a, patch_tgt=p_static_b,
        motion_ref=mot_zero, motion_tgt=mot_zero,
        frame_motion_ref=fmot_zero, frame_motion_tgt=fmot_zero,
    )
    assert res_true_static["visual_score"] >= 0.90
    assert res_true_static["has_verified_segment"] is True

    # Similar static composition with different spatial patch layout -> MUST REJECT
    p_static_diff = p_static_a.copy()
    p_static_diff[:, :6, :] = -p_static_diff[:, :6, :]
    res_sim_static = align_similarity_matrix(
        e_static @ e_static.T, ts, ts,
        embs_ref=e_static, embs_tgt=e_static,
        patch_ref=p_static_a, patch_tgt=p_static_diff,
        motion_ref=mot_zero, motion_tgt=mot_zero,
        frame_motion_ref=fmot_zero, frame_motion_tgt=fmot_zero,
    )
    assert res_sim_static["visual_score"] < 0.25
    assert "static_patch_reject" in res_sim_static["verification_flags"]

    # Static background with orthogonal moving foregrounds -> MUST REJECT
    mg_a = np.zeros((t, 8, 8), dtype=np.float32)
    mg_a[:, 1:3, 1:3] = 0.5
    mg_b = np.zeros((t, 8, 8), dtype=np.float32)
    mg_b[:, 5:7, 5:7] = 0.5
    fmot_active = np.full((t,), 4.0, dtype=np.float32)
    res_bg_diff = align_similarity_matrix(
        e_static @ e_static.T, ts, ts,
        embs_ref=e_static, embs_tgt=e_static,
        patch_ref=p_static_a, patch_tgt=p_static_a,
        motion_ref=mg_a, motion_tgt=mg_b,
        frame_motion_ref=fmot_active, frame_motion_tgt=fmot_active,
    )
    assert res_bg_diff["visual_score"] < 0.25
    assert "static_bg_motion_mismatch" in res_bg_diff["verification_flags"]


def test_v3_verified_segment_protection_and_multispeed_audio():
    import numpy as np
    from core.audio.v2_extractor import compare_audio_features, extract_band_fingerprint, extract_chroma_features
    from core.fusion import fuse_modalities

    # Verified 4s visual segment in long video with re-dubbed audio stays >= 60%
    fused = fuse_modalities(
        {
            "visual_score": 0.49,
            "clip_score": 0.87,
            "matched_duration_sec": 4.0,
            "has_verified_segment": True,
            "verification_flags": [],
            "coverage_ref": 0.02,
            "coverage_target": 0.14,
            "lag_seconds": -30.0,
            "matched_segments": [{"ref_start": 50.0, "ref_end": 54.0, "target_start": 80.0, "target_end": 84.0, "duration": 4.0, "confidence": 0.87, "speed_ratio": 1.0}],
        },
        {"audio_score": 0.20, "audio_available": True},
        {"text_score": 0.0, "text_meaningful": False, "text_status": "fast"},
    )
    assert fused["overall_score"] >= 60.0
    assert fused["has_verified_segment"] is True
    assert fused["match_type"] == "visual_match_only"

    # Multi-speed audio FFT (pitch-preserving 1.25x tempo like ffmpeg atempo=1.25)
    sr = 16000
    t = np.linspace(0, 30.0, sr * 30, endpoint=False, dtype=np.float32)
    freqs = 220.0 + 90.0 * np.sin(2 * np.pi * 0.25 * t)
    sig = (0.6 * np.sin(2 * np.pi * freqs * t) + 0.4 * np.sin(2 * np.pi * 1.5 * freqs * t)).astype(np.float32)
    # Pitch-preserving 1.25x compression by keeping 4 of every 5 80ms chunks
    chunk = int(0.08 * sr)
    chunks = [sig[i : i + chunk] for i in range(0, len(sig) - chunk, chunk)]
    sig_125 = np.concatenate([c for idx, c in enumerate(chunks) if idx % 5 != 4])
    fp1, fts1 = extract_band_fingerprint(sig)
    ch1, cts1 = extract_chroma_features(sig)
    fp2, fts2 = extract_band_fingerprint(sig_125)
    ch2, cts2 = extract_chroma_features(sig_125)
    ares = compare_audio_features(
        {"fp": fp1, "fp_ts": fts1, "chroma": ch1, "chroma_ts": cts1},
        {"fp": fp2, "fp_ts": fts2, "chroma": ch2, "chroma_ts": cts2},
    )
    assert ares["audio_score"] >= 0.70


def test_v4_unified_multimodal_and_text_only_match(tmp_path: Path):
    import numpy as np
    from core.fusion import fuse_modalities

    # Unavailable audio & insufficient text must output score=None in modalities, NOT 0% matched
    fused_unavail = fuse_modalities(
        {"visual_score": 0.92, "clip_score": 0.92, "matched_duration_sec": 10.0, "has_verified_segment": True, "coverage_ref": 1.0, "coverage_target": 1.0, "matched_segments": []},
        {"audio_score": None, "audio_available": False, "audio_segments": []},
        {"text_score": None, "text_meaningful": False, "text_state": "insufficient_data", "text_status": "無有效語音"},
    )
    assert fused_unavail["modalities"]["audio"]["status"] == "unavailable"
    assert fused_unavail["modalities"]["audio"]["score"] is None
    assert fused_unavail["modalities"]["text"]["status"] == "insufficient_data"
    assert fused_unavail["modalities"]["text"]["score"] is None
    assert fused_unavail["overall_score"] >= 85.0

    # Independent text-only match must classify as text_match_only, never different or visual dup
    fused_txt = fuse_modalities(
        {"visual_score": 0.10, "clip_score": 0.10, "matched_duration_sec": 0.0, "has_verified_segment": False, "coverage_ref": 0.0, "coverage_target": 0.0, "matched_segments": []},
        {"audio_score": 0.12, "audio_available": True, "audio_segments": []},
        {"text_score": 0.88, "text_meaningful": True, "text_state": "matched", "text_relation": "verbatim_overlap", "text_status": "語意=0.88", "text_segments": [{"ref_start": 0.0, "ref_end": 20.0, "target_start": 0.0, "target_end": 20.0, "duration": 20.0, "confidence": 0.88, "speed_ratio": 1.0}], "text_coverage_ref": 0.88, "text_coverage_target": 0.88},
    )
    assert fused_txt["match_type"] == "text_match_only"
    assert fused_txt["overall_score"] >= 60.0
    assert fused_txt["modalities"]["text"]["status"] == "matched"
    assert fused_txt["modalities"]["text"]["score"] == 88.0

    # Semantic-only text must NEVER boost overall or trigger text_match_only
    fused_sem = fuse_modalities(
        {"visual_score": 0.10, "clip_score": 0.10, "matched_duration_sec": 0.0, "has_verified_segment": False, "coverage_ref": 0.0, "coverage_target": 0.0, "matched_segments": []},
        {"audio_score": 0.12, "audio_available": True, "audio_segments": []},
        {"text_score": 0.82, "text_meaningful": True, "text_state": "semantic_only", "text_relation": "semantic_similar", "semantic_score": 0.82, "lexical_score": 0.02, "text_status": "semantic_similar", "text_segments": [], "text_coverage_ref": 0.0, "text_coverage_target": 0.0},
    )
    assert fused_sem["match_type"] == "different"
    assert fused_sem["overall_score"] < 40.0


def test_v4_geometry_verification_gate():
    import numpy as np
    from core.visual.v2_geometry import _pair_ransac_inliers, verify_segment_geometry

    # Textured synthetic frame vs rotated/unrelated frame
    rng = np.random.default_rng(123)
    img1 = np.zeros((240, 320), dtype=np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(20, 280)), int(rng.integers(20, 200))
        cv_r = int(rng.integers(8, 22))
        import cv2
        cv2.rectangle(img1, (x, y), (x + cv_r, y + cv_r), int(rng.integers(120, 255)), 2)
    img2_same = cv2.flip(img1, 1)  # hflip must pass!
    inl_flip, area_flip, mkp_flip = _pair_ransac_inliers(img1, img2_same)
    assert inl_flip >= 20
    assert area_flip >= 0.10
    assert mkp_flip >= 20

    img_diff = rng.integers(0, 255, size=(240, 320), dtype=np.uint8)
    inl_diff, _, _ = _pair_ransac_inliers(img1, img_diff)
    assert inl_diff < 12

    # Empty/missing paths -> tri-state inconclusive (never refuted)
    g_empty = verify_segment_geometry("", "", 0.0, 5.0, 0.0, 5.0)
    assert g_empty["verdict"] == "inconclusive"
    assert g_empty["verified"] is False


def test_v41_subtitle_cache_hash_and_text_localization(tmp_path: Path):
    from core.pipeline import VideoSimilarityEngine
    from core.text.v2_extractor import _lexical_containment, _align_text_segments
    from core.audio.v2_extractor import compare_audio_features
    import numpy as np

    eng = VideoSimilarityEngine(cache_dir=tmp_path)
    k1 = eng._config_tag(1.0, subtitle_text="WEBVTT\n\n00:00:00.000 --> 00:00:05.000\nAlpha text")
    k2 = eng._config_tag(1.0, subtitle_text="WEBVTT\n\n00:00:00.000 --> 00:00:05.000\nBeta text")
    k0 = eng._config_tag(1.0, subtitle_text=None)
    assert k1 != k2 and k1 != k0

    # Latin word 3-gram keeps unrelated long English low while verbatim stays high
    en_a = " ".join(["quantum entanglement particles interact instantaneously across vast cosmic distances"] * 6)
    en_b = " ".join(["classical orchestra musicians rehearse symphony movements before evening performance"] * 6)
    assert _lexical_containment(en_a, en_b) < 0.05
    assert _lexical_containment(en_a, en_a) == 1.0

    # Timestamped partial text alignment
    ref_cues = [
        {"start": 0.0, "end": 10.0, "text": "intro about galaxies and star formation"},
        {"start": 10.0, "end": 22.0, "text": "exact shared verbatim narration about neural networks and gradient descent optimization"},
        {"start": 22.0, "end": 35.0, "text": "closing remarks about ocean currents"},
    ]
    tgt_cues = [
        {"start": 0.0, "end": 15.0, "text": "completely unrelated cooking recipe with garlic and olive oil"},
        {"start": 15.0, "end": 27.0, "text": "exact shared verbatim narration about neural networks and gradient descent optimization"},
        {"start": 27.0, "end": 40.0, "text": "different closing about mountain hiking trails"},
    ]
    segs, cr, ct = _align_text_segments(ref_cues, tgt_cues, cross=False)
    assert len(segs) >= 1
    assert 8.0 <= segs[0]["ref_start"] <= 12.0
    assert 13.0 <= segs[0]["target_start"] <= 17.0

    # +-2 semitone Chroma circular roll tolerance in compare_audio_features
    rng = np.random.default_rng(7)
    ch1 = rng.uniform(0.0, 1.0, size=(60, 12)).astype(np.float32)
    ch1 /= np.linalg.norm(ch1, axis=1, keepdims=True)
    ch2 = np.roll(ch1, 2, axis=1)  # +2 semitones
    fp_dummy = np.ones((150, 24), dtype=np.float32) / np.sqrt(24.0)
    ts_fp = np.linspace(0, 15.0, 150, dtype=np.float32)
    ts_ch = np.linspace(0, 30.0, 60, dtype=np.float32)
    ares = compare_audio_features(
        {"fp": fp_dummy, "fp_ts": ts_fp, "chroma": ch1, "chroma_ts": ts_ch},
        {"fp": fp_dummy * 0.0, "fp_ts": ts_fp, "chroma": ch2, "chroma_ts": ts_ch},
        pitch_shift_tol=True,
    )
    assert ares["chroma_score"] >= 0.85
