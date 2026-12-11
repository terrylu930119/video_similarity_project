"""
Unified V2 Video Similarity Engine.

Coordinates in-memory decoding, GPU-batched visual/audio/text feature extraction,
content-addressed caching, two-stage batch indexing, and calibrated multimodal fusion.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import threading
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from utils.logger import logger
from core.cache import FeatureCache, file_sha256_fast
from core.decode import JobCanceledError, decode_media
from core.fusion import fuse_modalities
from core.visual.v2_extractor import (
    MODEL_SPECS,
    compute_video_descriptor,
    extract_visual_features,
)
from core.visual.v2_alignment import (
    align_similarity_matrix,
    compute_spatial_chamfer_matrix,
)
from core.visual.v2_geometry import verify_segment_geometry
from core.audio.v2_extractor import (
    compare_audio_features,
    extract_band_fingerprint,
    extract_chroma_features,
    extract_pann_windowed,
)
from core.text.v2_extractor import (
    compare_text_features,
    extract_text_embeddings,
    transcribe_in_memory,
)


ProgressFn = Optional[Callable[[str, int, str], None]]


class VideoSimilarityEngine:
    """Unified V4.0 Always-Full Multimodal Video Similarity Engine."""

    def __init__(
        self,
        cache_dir: Path | str = Path(".local_data/feature_cache"),
        visual_model: str = "dinov2_small",
        audio_mode: str = "fingerprint",
        whisper_model: str = "small",
    ) -> None:
        self.cache = FeatureCache(Path(cache_dir))
        self.visual_model = visual_model
        self.audio_mode = audio_mode
        self.whisper_model = whisper_model
        self._inflight_guard = threading.Lock()
        self._inflight_locks: Dict[str, threading.Lock] = {}

    def _get_key_lock(self, cache_key: str) -> threading.Lock:
        with self._inflight_guard:
            lk = self._inflight_locks.get(cache_key)
            if lk is None:
                lk = threading.Lock()
                self._inflight_locks[cache_key] = lk
            return lk

    def _config_tag(
        self,
        sample_fps: Optional[float],
        subtitle_text: Optional[str] = None,
        subtitle_lang: Optional[str] = None,
    ) -> str:
        sub_tag = ""
        if subtitle_text or subtitle_lang:
            raw_sub = f"{subtitle_lang or ''}\n{subtitle_text or ''}"
            sh = hashlib.sha1(raw_sub.encode("utf-8", errors="ignore")).hexdigest()[:10]
            sub_tag = f":sub_{sh}"
        return f"{self.visual_model}:{self.audio_mode}:{self.whisper_model}:multimodal:{sample_fps or 'auto'}{sub_tag}"

    def extract_features(
        self,
        video_path: str,
        media_id: Optional[str] = None,
        subtitle_text: Optional[str] = None,
        subtitle_lang: Optional[str] = None,
        mode: str = "multimodal",
        sample_fps: Optional[float] = None,
        progress_cb: ProgressFn = None,
        cancel_ev: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Extract (or load from cache) all multimodal features (Visual + Audio + Text)."""
        if cancel_ev is not None and cancel_ev.is_set():
            raise JobCanceledError("任務已取消")

        content_hash = file_sha256_fast(video_path)
        file_hash = f"{media_id}:{content_hash}" if media_id else content_hash
        cache_key = self.cache.make_key(
            file_hash, self._config_tag(sample_fps, subtitle_text=subtitle_text, subtitle_lang=subtitle_lang)
        )
        with self._get_key_lock(cache_key):
            if cancel_ev is not None and cancel_ev.is_set():
                raise JobCanceledError("任務已取消")
            cached = self.cache.load(cache_key)
            if cached is not None:
                if progress_cb:
                    progress_cb("extract", 95, "命中特徵快取")
                return cached

            if progress_cb:
                progress_cb("decode", 20, "解碼影格與音軌中")
            media = decode_media(video_path, sample_fps=sample_fps, decode_audio=True, autocrop=True, cancel_ev=cancel_ev)

            if cancel_ev is not None and cancel_ev.is_set():
                raise JobCanceledError("任務已取消")
            if progress_cb:
                progress_cb("visual", 45, f"提取視覺特徵 ({len(media.frames)} 幀)")
            visual_embs, patch_embs = extract_visual_features(media.frames, model_key=self.visual_model)
            video_desc = compute_video_descriptor(visual_embs)

            if cancel_ev is not None and cancel_ev.is_set():
                raise JobCanceledError("任務已取消")
            if progress_cb:
                progress_cb("audio", 65, "提取音訊特徵")
            audio_state = "ok" if media.audio_16k is not None else "unavailable"
            audio_status = "已提取音訊指紋與和聲" if media.audio_16k is not None else "無有效音軌"
            has_audio = media.audio_16k is not None
            try:
                fp, fp_ts = extract_band_fingerprint(media.audio_16k)
                chroma, chroma_ts = extract_chroma_features(media.audio_16k)
                if self.audio_mode in ("pann", "hybrid"):
                    pann, pann_ts = extract_pann_windowed(media.audio_32k)
                else:
                    pann = np.empty((0, 2048), dtype=np.float32)
                    pann_ts = np.empty((0,), dtype=np.float32)
            except JobCanceledError:
                raise
            except Exception as ae:
                logger.warning(f"[Audio] Modality extraction failed for {video_path}: {ae}")
                audio_state = "error"
                audio_status = f"音訊分析失敗: {str(ae)[:120]}"
                has_audio = False
                fp = np.empty((0, 24), dtype=np.float32)
                fp_ts = np.empty((0,), dtype=np.float32)
                chroma = np.empty((0, 12), dtype=np.float32)
                chroma_ts = np.empty((0,), dtype=np.float32)
                pann = np.empty((0, 2048), dtype=np.float32)
                pann_ts = np.empty((0,), dtype=np.float32)

            if cancel_ev is not None and cancel_ev.is_set():
                raise JobCanceledError("任務已取消")
            if progress_cb:
                progress_cb("transcribe", 80, "語音轉錄與語意分析")
            text_embs: Optional[np.ndarray] = None
            try:
                text_info = transcribe_in_memory(
                    media.audio_16k,
                    whisper_model=self.whisper_model,
                    subtitle_text=subtitle_text,
                    subtitle_lang=subtitle_lang,
                )
                if text_info["meaningful"] and text_info["transcript"]:
                    text_embs = extract_text_embeddings(text_info["transcript"])
                    if text_embs is None:
                        text_info["meaningful"] = False
                        text_info["state"] = "error"
                        text_info["status"] = "無法產生文本嵌入"
            except JobCanceledError:
                raise
            except Exception as te:
                logger.warning(f"[Text] Modality extraction failed for {video_path}: {te}")
                text_info = {
                    "transcript": "",
                    "segments": [],
                    "lang": subtitle_lang,
                    "source": "error",
                    "meaningful": False,
                    "state": "error",
                    "status": f"文本分析失敗: {str(te)[:120]}",
                }
                text_embs = None

            if cancel_ev is not None and cancel_ev.is_set():
                raise JobCanceledError("任務已取消")

            feat: Dict[str, Any] = {
                "meta": {
                    "path": video_path,
                    "media_id": file_hash,
                    "duration": media.info.duration,
                    "width": media.info.width,
                    "height": media.info.height,
                    "fps": media.info.fps,
                    "num_frames": len(media.frames),
                    "has_audio": has_audio,
                    "audio_state": audio_state,
                    "audio_status": audio_status,
                    "transcript": text_info["transcript"],
                    "text_segments": text_info.get("segments", []),
                    "lang": text_info["lang"],
                    "text_source": text_info["source"],
                    "text_meaningful": text_info["meaningful"],
                    "text_state": text_info.get("state", "ok" if text_info["meaningful"] else "insufficient_data"),
                    "text_status": text_info["status"],
                },
                "visual_embs": visual_embs,
                "visual_ts": media.timestamps,
                "video_desc": video_desc,
                "patch_embs": patch_embs,
                "motion_grids": media.motion_grids,
                "frame_motion": media.frame_motion,
                "fp": fp,
                "fp_ts": fp_ts,
                "chroma": chroma,
                "chroma_ts": chroma_ts,
                "pann": pann,
                "pann_ts": pann_ts,
                "text_embs": text_embs,
            }
            self.cache.save(cache_key, feat)
            if progress_cb:
                progress_cb("extract", 95, "特徵提取完成")
            return feat

    def compare_features(
        self,
        feat1: Dict[str, Any],
        feat2: Dict[str, Any],
        mode: str = "multimodal",
        weights: Optional[Dict[str, float]] = None,
        use_chamfer_rerank: bool = True,
        use_geometry_verify: bool = False,
        chamfer_symmetric: bool = True,
        chamfer_mode: Optional[str] = None,
        geometry_mode: Optional[str] = None,
        text_v41_matching: bool = True,
        audio_pitch_shift: bool = True,
    ) -> Dict[str, Any]:
        """Compare two pre-extracted feature dictionaries across all modalities."""
        c_mode = chamfer_mode or (("sym" if chamfer_symmetric else "asym") if use_chamfer_rerank else "off")
        g_mode = geometry_mode or ("hard" if use_geometry_verify else "off")
        spec = MODEL_SPECS[self.visual_model]
        e1 = feat1["visual_embs"]
        e2 = feat2["visual_embs"]
        p1 = feat1.get("patch_embs")
        p2 = feat2.get("patch_embs")
        mg1, mg2 = feat1.get("motion_grids"), feat2.get("motion_grids")
        fm1, fm2 = feat1.get("frame_motion"), feat2.get("frame_motion")

        sim_mat = e1 @ e2.T if (len(e1) > 0 and len(e2) > 0) else np.zeros((0, 0), dtype=np.float32)

        visual_res = align_similarity_matrix(
            sim_mat,
            feat1["visual_ts"],
            feat2["visual_ts"],
            sim_floor=spec["sim_floor"],
            high_ceil=spec["high_ceil"],
            embs_ref=e1, embs_tgt=e2,
            patch_ref=p1, patch_tgt=p2,
            motion_ref=mg1, motion_tgt=mg2,
            frame_motion_ref=fm1, frame_motion_tgt=fm2,
        )

        # Gated spatial Chamfer reranking for crop / PiP / FIVR remakes
        used_chamfer = False
        if (
            c_mode != "off"
            and visual_res["visual_score"] < 0.65
            and not visual_res.get("verification_flags")
            and sim_mat.size > 0
            and float(np.max(sim_mat)) >= 0.42
            and p1 is not None and p2 is not None
            and len(p1) > 1 and len(p2) > 1
        ):
            cc1 = float(np.mean(np.sum(e1[:-1] * e1[1:], axis=1)))
            cc2 = float(np.mean(np.sum(e2[:-1] * e2[1:], axis=1)))
            if cc1 < 0.96 and cc2 < 0.96:
                cham_mat = compute_spatial_chamfer_matrix(p1, p2, top_k=8, symmetric=(c_mode == "sym"))
                cham_res = align_similarity_matrix(
                    cham_mat,
                    feat1["visual_ts"],
                    feat2["visual_ts"],
                    sim_floor=0.60,
                    high_ceil=0.95,
                    embs_ref=e1, embs_tgt=e2,
                    patch_ref=p1, patch_tgt=p2,
                    motion_ref=mg1, motion_tgt=mg2,
                    frame_motion_ref=fm1, frame_motion_tgt=fm2,
                )
                if cham_res["visual_score"] > visual_res["visual_score"] and not cham_res.get("verification_flags"):
                    cham_res["verification_flags"] = ["chamfer_reranked"]
                    visual_res = cham_res
                    used_chamfer = True

        # On-demand 2D SIFT+RANSAC Geometric Verification Gate
        # Guard: do NOT penalize strong non-Chamfer global SW matches (clip_score >= 0.82)
        geom_stats: Optional[Dict[str, Any]] = None
        segs = visual_res.get("matched_segments") or []
        need_geom = (
            g_mode != "off"
            and len(segs) > 0
            and (
                used_chamfer
                or (0.30 <= visual_res["visual_score"] < 0.72 and visual_res.get("clip_score", 0.0) < 0.82)
            )
        )
        if need_geom:
            p_ref = feat1["meta"].get("path", "")
            p_tgt = feat2["meta"].get("path", "")
            primary_seg = max(segs, key=lambda s: s["duration"] * s["confidence"])
            geom_stats = verify_segment_geometry(
                p_ref, p_tgt,
                float(primary_seg["ref_start"]), float(primary_seg["ref_end"]),
                float(primary_seg["target_start"]), float(primary_seg["target_end"]),
            )
            flags = list(visual_res.get("verification_flags") or [])
            verdict = geom_stats.get("verdict", "confirmed" if geom_stats["verified"] else "inconclusive")
            if verdict == "confirmed":
                visual_res["has_verified_segment"] = True
                visual_res["geometry_verified"] = True
                flags.append("geometry_verified")
            elif g_mode == "hard" or verdict == "refuted":
                visual_res["has_verified_segment"] = False
                visual_res["geometry_verified"] = False
                flags.append("geometry_refuted" if verdict == "refuted" else "geometry_unverified")
                if used_chamfer or visual_res["visual_score"] < 0.65:
                    visual_res["visual_score"] = round(visual_res["visual_score"] * 0.55, 4)
                    visual_res["clip_score"] = round(visual_res["clip_score"] * 0.55, 4)
            else:
                # Tri-state inconclusive: low-texture/low-res lack of SIFT evidence != refutation
                visual_res["geometry_verified"] = False
                flags.append("geometry_inconclusive")
            visual_res["verification_flags"] = sorted(set(flags))

        audio_res = compare_audio_features(feat1, feat2, audio_mode=self.audio_mode, pitch_shift_tol=audio_pitch_shift)
        for meta_side in (feat1.get("meta") or {}, feat2.get("meta") or {}):
            if meta_side.get("audio_state") == "error":
                audio_res["audio_available"] = False
                audio_res["audio_score"] = None
                audio_res["audio_state"] = "error"
                audio_res["audio_status"] = meta_side.get("audio_status") or "音訊分析失敗"
                break

        t1 = {
            "transcript": feat1["meta"].get("transcript", ""),
            "segments": feat1["meta"].get("text_segments", []),
            "lang": feat1["meta"].get("lang"),
            "source": feat1["meta"].get("text_source", ""),
            "state": feat1["meta"].get("text_state", ""),
            "meaningful": feat1["meta"].get("text_meaningful", False),
            "status": feat1["meta"].get("text_status", ""),
            "embs": feat1.get("text_embs"),
        }
        t2 = {
            "transcript": feat2["meta"].get("transcript", ""),
            "segments": feat2["meta"].get("text_segments", []),
            "lang": feat2["meta"].get("lang"),
            "source": feat2["meta"].get("text_source", ""),
            "state": feat2["meta"].get("text_state", ""),
            "meaningful": feat2["meta"].get("text_meaningful", False),
            "status": feat2["meta"].get("text_status", ""),
            "embs": feat2.get("text_embs"),
        }
        text_res = compare_text_features(t1, t2, text_v41_matching=text_v41_matching)

        fused = fuse_modalities(visual_res, audio_res, text_res, weights=weights, text_v41_matching=text_v41_matching)
        if geom_stats is not None:
            fused["geometry_stats"] = geom_stats
        fused["ref_transcript"] = feat1["meta"].get("transcript", "")
        fused["target_transcript"] = feat2["meta"].get("transcript", "")
        return fused

    def compare_files(
        self,
        path1: str,
        path2: str,
        mode: str = "full",
        weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        f1 = self.extract_features(path1, mode=mode)
        f2 = self.extract_features(path2, mode=mode)
        return self.compare_features(f1, f2, mode=mode, weights=weights)

    def compare_one_to_many(
        self,
        ref_feat: Dict[str, Any],
        target_feats: List[Dict[str, Any]],
        mode: str = "full",
        weights: Optional[Dict[str, float]] = None,
        prefilter_top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Compare 1 reference against N targets (with optional descriptor pre-filtering for large N)."""
        if not target_feats:
            return []
        indices = list(range(len(target_feats)))
        if prefilter_top_k and len(target_feats) > prefilter_top_k:
            ref_d = ref_feat["video_desc"]
            mat = np.stack([t["video_desc"] for t in target_feats], axis=0)
            coarse = mat @ ref_d
            indices = list(np.argsort(coarse)[::-1][:prefilter_top_k])

        results: List[Dict[str, Any]] = []
        for idx in indices:
            res = self.compare_features(ref_feat, target_feats[idx], mode=mode, weights=weights)
            res["target_index"] = idx
            results.append(res)
        return results

    def compare_all_pairs(
        self,
        feats: List[Dict[str, Any]],
        mode: str = "full",
        weights: Optional[Dict[str, float]] = None,
        coarse_threshold: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """
        Compare all N*(N-1)/2 pairs. Uses fast coarse descriptor matrix multiplication
        to skip obvious non-matches when N > 40.
        """
        n = len(feats)
        if n < 2:
            return []
        descs = np.stack([f["video_desc"] for f in feats], axis=0)
        coarse_mat = descs @ descs.T
        use_prefilter = n > 40

        results: List[Dict[str, Any]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if use_prefilter and float(coarse_mat[i, j]) < coarse_threshold:
                    continue
                res = self.compare_features(feats[i], feats[j], mode=mode, weights=weights)
                res["ref_index"] = i
                res["target_index"] = j
                results.append(res)
        return results
