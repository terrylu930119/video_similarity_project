"""
V2 In-Memory Batched ASR & Chunked Semantic Text Similarity.

Improvements over legacy:
- Feeds in-memory 16kHz float32 audio directly to Faster-Whisper BatchedInferencePipeline
  with vad_filter=True (zero temp WAV files on disk).
- Chunks long transcripts into overlapping windows so partial clips & long videos
  do not lose information to 128-token truncation.
- Combines calibrated chunk semantic similarity with lexical n-gram containment.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
from difflib import SequenceMatcher

import numpy as np
import torch
from backend.config import MODEL_DIR
from core.model_store import model_snapshot
from utils.gpu_utils import gpu_manager
from utils.logger import logger
from core.text.utils import is_meaningful_text, is_excessive_repetition, is_hallucination_phrase
from core.visual.v2_alignment import calibrate_cosine


EMBEDDER_REPO = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
EMBEDDER_FILES = (
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "1_Pooling/config.json",
)


def _whisper_model_path(model_size: str) -> Path:
    local_path = Path(model_size)
    if local_path.is_dir():
        if not (local_path / "tokenizer.json").is_file():
            raise FileNotFoundError(f"Missing Faster-Whisper tokenizer: {local_path / 'tokenizer.json'}")
        return local_path

    from faster_whisper.utils import _MODELS
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(model_size)
    repo_id = model_size if "/" in model_size else _MODELS.get(model_size)
    if repo_id is None:
        raise ValueError(f"Unknown Faster-Whisper model: {model_size}")

    return model_snapshot(
        repo_id,
        ("config.json", "model.bin", "tokenizer.json", "vocabulary.*"),
        local_dir=MODEL_DIR / "faster-whisper" / model_size,
        optional_files=("preprocessor_config.json",),
    )


class TextModelManager:
    """Thread-safe lazy loader for Faster-Whisper & SentenceTransformer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._whisper_pipelines: Dict[str, Any] = {}
        self._st_model: Any = None

    def get_whisper(self, model_size: str = "small"):
        with self._lock:
            if model_size in self._whisper_pipelines:
                return self._whisper_pipelines[model_size]
            from faster_whisper import BatchedInferencePipeline, WhisperModel
            gpu_manager.initialize()
            device = "cuda" if gpu_manager.get_device().type == "cuda" else "cpu"
            compute_type = "int8_float16" if device == "cuda" else "int8"
            logger.info(f"[TextV2] Loading Faster-Whisper '{model_size}' ({compute_type}) on {device}...")
            model_path = str(_whisper_model_path(model_size))
            try:
                base = WhisperModel(model_path, device=device, compute_type=compute_type)
            except Exception:
                fallback_ct = "float16" if device == "cuda" else "int8"
                base = WhisperModel(model_path, device=device, compute_type=fallback_ct)
            pipe = BatchedInferencePipeline(model=base)
            self._whisper_pipelines[model_size] = pipe
            logger.info(f"[TextV2] Faster-Whisper '{model_size}' ready.")
            return pipe

    def get_embedder(self):
        with self._lock:
            if self._st_model is not None:
                return self._st_model
            from sentence_transformers import SentenceTransformer
            gpu_manager.initialize()
            device = "cuda" if gpu_manager.get_device().type == "cuda" else "cpu"
            logger.info(f"[TextV2] Loading SentenceTransformer on {device}...")
            model_path = model_snapshot(EMBEDDER_REPO, EMBEDDER_FILES)
            model = SentenceTransformer(str(model_path), device="cpu", local_files_only=True)
            if device == "cuda":
                model = model.to("cuda").half()
            model.eval()
            self._st_model = model
            return self._st_model

    def unload_all(self) -> None:
        with self._lock:
            self._whisper_pipelines.clear()
            self._st_model = None
        gpu_manager.clear_gpu_memory()

    def status(self) -> Dict[str, Any]:
        return {
            "whisper_loaded": list(self._whisper_pipelines.keys()),
            "embedder_loaded": self._st_model is not None,
        }


text_model_manager = TextModelManager()


def _parse_ts_sec(ts_str: str) -> float:
    parts = ts_str.replace(",", ".").split(":")
    if len(parts) == 3:
        return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    if len(parts) == 2:
        return float(parts[0]) * 60.0 + float(parts[1])
    return 0.0


def parse_subtitle_cues(raw_text: str) -> List[Dict[str, Any]]:
    """Parse VTT/SRT timestamped cues into [{start, end, text}]."""
    cues: List[Dict[str, Any]] = []
    cur_s, cur_e = None, None
    buf: List[str] = []
    ts_re = re.compile(r"^((?:\d{1,}:\d{2}|\d{1,2}):\d{2}[\.,]\d{3})\s*-->\s*((?:\d{1,}:\d{2}|\d{1,2}):\d{2}[\.,]\d{3})")

    def _flush():
        nonlocal cur_s, cur_e, buf
        if cur_s is not None and cur_e is not None and buf:
            txt = re.sub(r"<[^>]+>", "", " ".join(buf)).strip()
            if txt and cur_e > cur_s and (not cues or cues[-1]["text"] != txt or cur_s >= cues[-1]["end"]):
                cues.append({"start": round(cur_s, 2), "end": round(cur_e, 2), "text": txt})
        cur_s, cur_e, buf = None, None, []

    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            _flush()
            continue
        if s.startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE")) or re.match(r"^\d+$", s):
            continue
        m = ts_re.match(s)
        if m:
            _flush()
            cur_s, cur_e = _parse_ts_sec(m.group(1)), _parse_ts_sec(m.group(2))
            continue
        if cur_s is not None:
            buf.append(s)
    _flush()
    return cues


def clean_subtitle_text(raw_text: str) -> str:
    """Strip VTT/SRT timestamps, tags, and metadata lines."""
    lines = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("WEBVTT", "Kind:", "Language:", "NOTE", "STYLE")):
            continue
        if re.match(r"^\d+$", s):
            continue
        if re.match(r"^\d{1,2}:\d{2}(:\d{2})?[\.,]\d{3}\s*-->", s):
            continue
        s = re.sub(r"<[^>]+>", "", s).strip()
        if s and (not lines or lines[-1] != s):
            lines.append(s)
    return " ".join(lines)


def transcribe_in_memory(
    audio_16k: Optional[np.ndarray],
    whisper_model: str = "small",
    subtitle_text: Optional[str] = None,
    subtitle_lang: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Use subtitle_text if provided; otherwise run single-pass batched in-memory Faster-Whisper.
    Returns {transcript, segments, lang, source, meaningful, status, state}.
    """
    if subtitle_text:
        cues = parse_subtitle_cues(subtitle_text)
        cleaned = clean_subtitle_text(subtitle_text)
        ok, _ = is_meaningful_text(cleaned, min_length=12)
        if ok:
            resolved_lang = subtitle_lang or _detect_script_family(cleaned)
            return {
                "transcript": cleaned,
                "segments": cues,
                "lang": resolved_lang,
                "source": "subtitle",
                "meaningful": True,
                "state": "ok",
                "status": f"官方字幕就緒 ({resolved_lang})",
            }

    if audio_16k is None or audio_16k.size < 16000:
        return {
            "transcript": "",
            "segments": [],
            "lang": None,
            "source": "none",
            "meaningful": False,
            "state": "unavailable",
            "status": "無有效音訊軌",
        }

    # Fast RMS & peak energy check to skip pure silence before touching Whisper
    rms = float(np.sqrt(np.mean(audio_16k * audio_16k)))
    if float(np.max(np.abs(audio_16k))) < 1e-4 or rms < 1e-4:
        return {
            "transcript": "",
            "segments": [],
            "lang": None,
            "source": "none",
            "meaningful": False,
            "state": "unavailable",
            "status": "音訊靜音",
        }

    try:
        pipe = text_model_manager.get_whisper(whisper_model)
        dur_sec = float(len(audio_16k) / 16000.0)

        segs_iter, info = pipe.transcribe(
            audio_16k,
            batch_size=16,
            beam_size=1,
            vad_filter=True,
            vad_parameters={"threshold": 0.28, "min_silence_duration_ms": 450},
            condition_on_previous_text=False,
        )
        segments: List[Dict[str, Any]] = []
        parts: List[str] = []
        for s in segs_iter:
            txt = (s.text or "").strip()
            if txt:
                parts.append(txt)
                segments.append({
                    "start": round(float(s.start), 2),
                    "end": round(float(s.end), 2),
                    "text": txt,
                })
        transcript = " ".join(parts).strip()
        lang = getattr(info, "language", None) or "unknown"

        if not transcript or is_excessive_repetition(transcript) or is_hallucination_phrase(transcript):
            return {
                "transcript": "",
                "segments": [],
                "lang": lang,
                "source": "asr",
                "meaningful": False,
                "state": "insufficient_data",
                "status": "無有效語音或偵測為重複幻覺",
            }

        if dur_sec >= 60.0 and len(transcript) < 25:
            return {
                "transcript": transcript,
                "segments": segments,
                "lang": lang,
                "source": "asr",
                "meaningful": False,
                "state": "insufficient_data",
                "status": "背景音樂過強，有效語音不足",
            }

        ok, reason = is_meaningful_text(transcript, min_length=12)
        if not ok:
            return {
                "transcript": transcript,
                "segments": segments,
                "lang": lang,
                "source": "asr",
                "meaningful": False,
                "state": "insufficient_data",
                "status": reason,
            }

        return {
            "transcript": transcript,
            "segments": segments,
            "lang": lang,
            "source": "asr",
            "meaningful": True,
            "state": "ok",
            "status": f"ASR 轉錄完成 ({lang})",
        }
    except Exception as e:
        logger.warning(f"[TextV2] ASR failed: {e}")
        return {
            "transcript": "",
            "segments": [],
            "lang": None,
            "source": "error",
            "meaningful": False,
            "state": "error",
            "status": f"轉錄失敗: {e}",
        }


def chunk_text(text: str, window_chars: int = 180, stride_chars: int = 110) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= window_chars:
        return [text]
    chunks: List[str] = []
    pos = 0
    while pos < len(text):
        end = min(len(text), pos + window_chars)
        chunks.append(text[pos:end])
        if end == len(text):
            break
        pos += stride_chars
    return chunks


def _detect_script_family(text: str) -> str:
    non_ws = [c for c in text if not c.isspace()]
    total = max(1, len(non_ws))
    kana = sum(1 for c in non_ws if "\u3040" <= c <= "\u30ff")
    if kana / total >= 0.05:
        return "ja"
    han = sum(1 for c in non_ws if "\u4e00" <= c <= "\u9fff")
    if han / total >= 0.30:
        return "zh"
    hangul = sum(1 for c in non_ws if "\uac00" <= c <= "\ud7af")
    if hangul / total >= 0.15:
        return "ko"
    return "latin"


def _is_cross_lingual(t1: Dict[str, Any], t2: Dict[str, Any]) -> Tuple[bool, str, str]:
    def _norm(lang: Optional[str], txt: str) -> tuple[str, bool]:
        if lang:
            low = lang.strip().lower()
            if low not in ("", "unknown", "sub", "latin"):
                if low.startswith("zh"):
                    return "zh", True
                return low.split("-")[0], True
        return _detect_script_family(txt), False

    l1, k1 = _norm(t1.get("lang"), t1.get("transcript", ""))
    l2, k2 = _norm(t2.get("lang"), t2.get("transcript", ""))
    if k1 and k2:
        return l1 != l2, l1, l2
    s1 = _detect_script_family(t1.get("transcript", ""))
    s2 = _detect_script_family(t2.get("transcript", ""))
    return s1 != s2, l1, l2


def extract_text_embeddings(transcript: str) -> Optional[np.ndarray]:
    if not transcript:
        return None
    script = _detect_script_family(transcript)
    if script == "zh":
        win, stride = 140, 85
    elif script in ("ja", "ko"):
        win, stride = 210, 125
    else:
        win, stride = 300, 180
    chunks = chunk_text(transcript, window_chars=win, stride_chars=stride)
    if not chunks:
        return None
    model = text_model_manager.get_embedder()
    with torch.inference_mode():
        embs = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(embs, dtype=np.float32)


def _char_ngram_containment(t1: str, t2: str, n: int = 4) -> float:
    s1 = re.sub(r"\s+", " ", t1.lower()).strip()
    s2 = re.sub(r"\s+", " ", t2.lower()).strip()
    if len(s1) < n or len(s2) < n:
        return 0.0
    g1 = {s1[i:i + n] for i in range(len(s1) - n + 1)}
    g2 = {s2[i:i + n] for i in range(len(s2) - n + 1)}
    if not g1 or not g2:
        return 0.0
    inter = len(g1 & g2)
    return inter / float(min(len(g1), len(g2)))


def _word_ngram_containment(t1: str, t2: str, n: int = 3) -> float:
    w1 = re.findall(r"[a-z0-9']+", t1.lower())
    w2 = re.findall(r"[a-z0-9']+", t2.lower())
    if len(w1) < n or len(w2) < n:
        return _char_ngram_containment(t1, t2, n=4)
    g1 = {tuple(w1[i:i + n]) for i in range(len(w1) - n + 1)}
    g2 = {tuple(w2[i:i + n]) for i in range(len(w2) - n + 1)}
    if not g1 or not g2:
        return 0.0
    return len(g1 & g2) / float(min(len(g1), len(g2)))


def _lexical_containment(t1: str, t2: str) -> float:
    s1 = _detect_script_family(t1)
    s2 = _detect_script_family(t2)
    if s1 == "latin" and s2 == "latin":
        return _word_ngram_containment(t1, t2, n=3)
    return _char_ngram_containment(t1, t2, n=4)


def _window_grams(text: str) -> set:
    if _detect_script_family(text) == "latin":
        words = re.findall(r"[\w']+", text.casefold())
        if len(words) >= 3:
            return {tuple(words[i:i+3]) for i in range(len(words)-2)}
    chars = re.sub(r"\s+", "", text.casefold())
    return {chars[i:i+4] for i in range(len(chars)-3)}


def _group_cues(cues: List[Dict[str, Any]], win_sec: float = 10.0) -> List[Dict[str, Any]]:
    """Group timestamped cues into ~10s overlapping-free windows for localized text matching."""
    if not cues:
        return []
    groups: List[Dict[str, Any]] = []
    cur_s = float(cues[0].get("start", 0.0))
    cur_e = float(cues[0].get("end", cur_s))
    cur_txt: List[str] = [str(cues[0].get("text", "")).strip()]
    for c in cues[1:]:
        cs = float(c.get("start", 0.0))
        ce = float(c.get("end", cs))
        txt = str(c.get("text", "")).strip()
        if (ce - cur_s) <= win_sec or not cur_txt:
            cur_e = max(cur_e, ce)
            if txt:
                cur_txt.append(txt)
        else:
            joined = " ".join(cur_txt).strip()
            if joined:
                groups.append({"start": cur_s, "end": cur_e, "text": joined})
            cur_s, cur_e, cur_txt = cs, ce, ([txt] if txt else [])
    joined = " ".join(cur_txt).strip()
    if joined:
        groups.append({"start": cur_s, "end": cur_e, "text": joined})
    return groups


def _exact_cue_run(ref, target):
    """Locate a complete, verbatim sequence of timed cues before grouping into windows."""
    if min(len(ref), len(target)) < 2:
        return None
    def keys(cues):
        return [" ".join(c["text"].casefold().split()) for c in cues]
    a, b = keys(ref), keys(target)
    if min(sum(map(len, a)), sum(map(len, b))) < 16:
        return None
    i, j, n = SequenceMatcher(None, a, b, autojunk=False).find_longest_match()
    if n != min(len(a), len(b)):
        return None
    return [(i + k, j + k, 1.0) for k in range(n)]


def _consistent_windows(pairs, ref, target):
    """Check for repeated offset evidence before treating two long tracks as translations."""
    if min(len(ref), len(target)) < 4:
        return pairs
    offsets = [ref[i]["start"] - target[j]["start"] for i, j, _ in pairs]
    retained = []
    # Longer tracks offer more opportunities for accidental semantic matches.
    required_neighbors = 2 if min(len(ref), len(target)) >= 10 else 1
    for (i, j, score), offset in zip(pairs, offsets):
        neighbors = 0
        for (k, l, _), other in zip(pairs, offsets):
            if (i-k)*(j-l) > 0 and abs(offset - other) <= 4 + 0.15 * abs(ref[i]["start"] - ref[k]["start"]):
                neighbors += 1
                if neighbors >= required_neighbors:
                    retained.append((i, j, score))
                    break
    return retained


def _align_text_segments(
    s_ref: List[Dict[str, Any]],
    s_tgt: List[Dict[str, Any]],
    cross: bool,
) -> Tuple[List[Dict[str, Any]], float, float]:
    """Localize matching timestamped cue windows using lexical shingles (or embeddings if cross-lingual)."""
    g_ref = _group_cues(s_ref, win_sec=8.0)
    g_tgt = _group_cues(s_tgt, win_sec=8.0)
    if not g_ref or not g_tgt:
        return [], 0.0, 0.0

    r_dur = max(1e-3, float(s_ref[-1]["end"]) - float(s_ref[0]["start"]))
    t_dur = max(1e-3, float(s_tgt[-1]["end"]) - float(s_tgt[0]["start"]))

    matched_pairs: List[Tuple[int, int, float]] = []
    exact = None if cross else _exact_cue_run(s_ref, s_tgt)
    if exact:
        g_ref, g_tgt, matched_pairs = s_ref, s_tgt, exact
    elif cross:
        model = text_model_manager.get_embedder()
        with torch.inference_mode():
            both = model.encode([g["text"] for g in g_ref + g_tgt], convert_to_numpy=True,
                                normalize_embeddings=True, show_progress_bar=False)
        vectors = np.asarray(both, dtype=np.float32)
        sim = vectors[:len(g_ref)] @ vectors[len(g_ref):].T
        reverse = sim.argmax(axis=0)
        for i in range(len(g_ref)):
            j = int(np.argmax(sim[i]))
            if reverse[j] == i and float(sim[i, j]) >= 0.62:
                matched_pairs.append((i, j, float(sim[i, j])))
    else:
        # Build each window once. Only score pairs that share a shingle.
        index = defaultdict(list)
        targets = [_window_grams(g["text"]) for g in g_tgt]
        for j, grams in enumerate(targets):
            for gram in grams:
                index[gram].append(j)
        for i, gr in enumerate(g_ref):
            grams = _window_grams(gr["text"])
            counts = defaultdict(int)
            for gram in grams:
                for j in index[gram]:
                    counts[j] += 1
            if counts:
                score, _, j = max((n / min(len(grams), len(targets[j])), -abs(i-j), j)
                                  for j, n in counts.items())
                if score >= 0.25:
                    matched_pairs.append((i, j, score))

    if cross:
        matched_pairs = _consistent_windows(matched_pairs, g_ref, g_tgt)
    if not matched_pairs:
        return [], 0.0, 0.0

    # Merge contiguous matched cue windows
    segs: List[Dict[str, Any]] = []
    # One target cue window cannot substantiate several independent matches.
    best_by_target = {}
    for pair in matched_pairs:
        j = pair[1]
        if j not in best_by_target or pair[2] > best_by_target[j][2]:
            best_by_target[j] = pair
    for i, j, sc in sorted(best_by_target.values()):
        rs, re_ = float(g_ref[i]["start"]), float(g_ref[i]["end"])
        ts, te = float(g_tgt[j]["start"]), float(g_tgt[j]["end"])
        if segs and rs <= segs[-1]["ref_end"] + 4.0 and 0 <= ts - segs[-1]["target_end"] <= 6.0:
            segs[-1]["ref_end"] = round(max(segs[-1]["ref_end"], re_), 2)
            segs[-1]["target_start"] = round(min(segs[-1]["target_start"], ts), 2)
            segs[-1]["target_end"] = round(max(segs[-1]["target_end"], te), 2)
            segs[-1]["duration"] = round(max(segs[-1]["ref_end"] - segs[-1]["ref_start"], segs[-1]["target_end"] - segs[-1]["target_start"]), 2)
            segs[-1]["confidence"] = round(max(segs[-1]["confidence"], sc), 4)
        else:
            segs.append({
                "ref_start": round(rs, 2),
                "ref_end": round(re_, 2),
                "target_start": round(ts, 2),
                "target_end": round(te, 2),
                "duration": round(max(re_ - rs, te - ts), 2),
                "confidence": round(sc, 4),
                "speed_ratio": 1.0,
            })

    for segment in segs:
        segment["speed_ratio"] = round((segment["ref_end"] - segment["ref_start"]) /
                                       max(0.01, segment["target_end"] - segment["target_start"]), 3)
    cov_r = min(1.0, sum(max(0.0, s["ref_end"] - s["ref_start"]) for s in segs) / r_dur)
    cov_t = min(1.0, sum(max(0.0, s["target_end"] - s["target_start"]) for s in segs) / t_dur)
    return segs, round(cov_r, 4), round(cov_t, 4)


def compare_text_features(
    t1: Dict[str, Any],
    t2: Dict[str, Any],
    text_v41_matching: bool = True,
) -> Dict[str, Any]:
    """Compare chunked text embeddings + n-gram containment and return independent modality evidence."""
    m1 = bool(t1.get("meaningful"))
    m2 = bool(t2.get("meaningful"))
    if not m1 or not m2:
        bad = t2 if t2.get("state") == "error" or m1 else t1
        state = bad.get("state") or ("unavailable" if bad.get("source") == "none" else "error" if bad.get("source") == "error" else "insufficient_data")
        return {
            "text_score": None,
            "text_meaningful": False,
            "text_state": state,
            "text_status": bad.get("status") or "文本資料不足",
            "text_relation": "unavailable",
            "text_segments": [],
            "text_coverage_ref": 0.0,
            "text_coverage_target": 0.0,
            "semantic_score": 0.0,
            "lexical_score": 0.0,
            "lang_ref": t1.get("lang"),
            "lang_target": t2.get("lang"),
        }

    e1 = t1.get("embs")
    e2 = t2.get("embs")
    if e1 is None or e2 is None or len(e1) == 0 or len(e2) == 0:
        return {
            "text_score": None,
            "text_meaningful": False,
            "text_state": "insufficient_data",
            "text_status": "無文本嵌入",
            "text_relation": "unavailable",
            "text_segments": [],
            "text_coverage_ref": 0.0,
            "text_coverage_target": 0.0,
            "semantic_score": 0.0,
            "lexical_score": 0.0,
            "lang_ref": t1.get("lang"),
            "lang_target": t2.get("lang"),
        }

    sim_mat = e1 @ e2.T  # (C1, C2)
    max_row = float(np.mean(np.max(sim_mat, axis=1)))
    max_col = float(np.mean(np.max(sim_mat, axis=0)))
    best_contain = max(max_row, max_col)
    sym_mean = 0.5 * (max_row + max_col)
    raw_chunk = 0.65 * best_contain + 0.35 * sym_mean

    d1 = np.mean(e1, axis=0)
    d1 = d1 / max(1e-6, float(np.linalg.norm(d1)))
    d2 = np.mean(e2, axis=0)
    d2 = d2 / max(1e-6, float(np.linalg.norm(d2)))
    doc_sim = float(np.dot(d1, d2))

    len_ratio = min(len(e1), len(e2)) / max(1, max(len(e1), len(e2)))
    if len_ratio >= 0.5:
        raw_sem = 0.55 * raw_chunk + 0.45 * doc_sim
    else:
        raw_sem = 0.85 * raw_chunk + 0.15 * doc_sim

    cross, l1, l2 = _is_cross_lingual(t1, t2)
    s_ref = t1.get("segments") or []
    s_tgt = t2.get("segments") or []

    if not text_v41_matching:
        if cross:
            sem_cal = calibrate_cosine(raw_sem, low_floor=0.40, high_ceil=0.83)
            score = round(sem_cal, 4)
            lex_score = 0.0
            status_str = f"跨語言 ({l1}↔{l2}) 語意={sem_cal:.2f}"
        else:
            sem_cal = calibrate_cosine(raw_sem, low_floor=0.35, high_ceil=0.94)
            ngram_c = _char_ngram_containment(t1.get("transcript", ""), t2.get("transcript", ""), n=4)
            score = round(float(np.clip(0.75 * sem_cal + 0.25 * ngram_c, 0.0, 1.0)), 4)
            lex_score = round(float(ngram_c), 4)
            status_str = f"語意={sem_cal:.2f}, 詞組重合={ngram_c:.2f}"

        txt_segs: List[Dict[str, Any]] = []
        cov_r = 0.0
        cov_t = 0.0
        if score >= 0.55 and s_ref and s_tgt:
            r0, r1 = float(s_ref[0]["start"]), float(s_ref[-1]["end"])
            t0, t1_e = float(s_tgt[0]["start"]), float(s_tgt[-1]["end"])
            if r1 > r0 and t1_e > t0:
                txt_segs = [{
                    "ref_start": round(r0, 2),
                    "ref_end": round(r1, 2),
                    "target_start": round(t0, 2),
                    "target_end": round(t1_e, 2),
                    "duration": round(max(r1 - r0, t1_e - t0), 2),
                    "confidence": score,
                    "speed_ratio": 1.0,
                }]
                cov_r = round(score, 4)
                cov_t = round(score, 4)

        return {
            "text_score": score,
            "text_meaningful": True,
            "text_state": "matched" if score >= 0.60 else "not_matched",
            "text_status": status_str,
            "text_relation": "cross_lingual_match" if (cross and score >= 0.60) else ("verbatim_overlap" if score >= 0.60 else "unrelated"),
            "text_segments": txt_segs,
            "text_coverage_ref": cov_r,
            "text_coverage_target": cov_t,
            "semantic_score": round(float(sem_cal), 4),
            "lexical_score": lex_score,
            "lang_ref": l1,
            "lang_target": l2,
        }

    # V4.1 Text Matching: Latin word 3-gram vs CJK char 4-gram, 4-way relation, timestamped chunk alignment
    if cross:
        sem_cal = calibrate_cosine(raw_sem, low_floor=0.40, high_ceil=0.83)
        lex_score = 0.0
        if sem_cal >= 0.65:
            text_rel = "cross_lingual_match"
        elif sem_cal >= 0.50:
            text_rel = "semantic_similar"
        else:
            text_rel = "unrelated"
        score = round(sem_cal, 4)
        status_str = f"跨語言 ({l1}↔{l2}) 語意={sem_cal:.2f}"
    else:
        sem_cal = calibrate_cosine(raw_sem, low_floor=0.35, high_ceil=0.94)
        ngram_c = _lexical_containment(t1.get("transcript", ""), t2.get("transcript", ""))
        lex_score = round(float(ngram_c), 4)
        if ngram_c >= 0.35 or (ngram_c >= 0.18 and sem_cal >= 0.60):
            text_rel = "verbatim_overlap"
            score = round(float(np.clip(0.55 * sem_cal + 0.45 * min(1.0, ngram_c * 1.4), 0.0, 1.0)), 4)
        elif sem_cal >= 0.62:
            text_rel = "semantic_similar"
            score = round(float(np.clip(0.60 * sem_cal + 0.40 * ngram_c, 0.0, 1.0)), 4)
        else:
            text_rel = "unrelated"
            score = round(float(np.clip(0.65 * sem_cal + 0.35 * ngram_c, 0.0, 1.0)), 4)
        status_str = f"{text_rel} · 語意={sem_cal:.2f}, 詞組重合={ngram_c:.2f}"

    txt_segs, cov_r, cov_t = ([], 0.0, 0.0)
    if text_rel in ("verbatim_overlap", "cross_lingual_match") and s_ref and s_tgt:
        txt_segs, cov_r, cov_t = _align_text_segments(s_ref, s_tgt, cross=cross)
        if cross and not txt_segs and min(len(_group_cues(s_ref, 8)), len(_group_cues(s_tgt, 8))) >= 4:
            text_rel = "semantic_similar"
            score = round(0.60 * sem_cal, 4)
            status_str += "，缺少一致的時間對應"

    txt_state = (
        "matched" if text_rel in ("verbatim_overlap", "cross_lingual_match")
        else "semantic_only" if text_rel == "semantic_similar"
        else "not_matched"
    )
    return {
        "text_score": score,
        "text_meaningful": True,
        "text_state": txt_state,
        "text_status": status_str,
        "text_relation": text_rel,
        "text_segments": txt_segs,
        "text_coverage_ref": cov_r,
        "text_coverage_target": cov_t,
        "semantic_score": round(float(sem_cal), 4),
        "lexical_score": lex_score,
        "lang_ref": l1,
        "lang_target": l2,
    }
