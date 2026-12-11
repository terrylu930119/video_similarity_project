"""
Reproducible benchmark runner for Legacy vs V2 video similarity engines.

Measures:
- Accuracy, Precision, Recall, F1, ROC-AUC, FPR, FNR across 10 scenarios
- Per-scenario mean/min/max scores & temporal localization IoU
- Cold & cached processing time, throughput (videos/min)
- CPU%, Peak RAM MB, GPU% (via nvidia-smi), Peak CUDA VRAM MB, Cache disk MB
- 30-video batch scale indexing & comparison benchmark
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch
from sklearn.metrics import roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

MANIFEST_PATH = ROOT_DIR / "benchmarks" / "corpus" / "manifest.json"


class ResourceMonitor:
    """Background resource sampler for CPU%, RSS RAM, and GPU utilization."""

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.proc = psutil.Process(os.getpid())
        self.cpu_samples: List[float] = []
        self.ram_samples_mb: List[float] = []
        self.gpu_samples: List[float] = []
        self.vram_smi_mb: List[float] = []

    def _poll_nvidia_smi(self) -> Tuple[Optional[float], Optional[float]]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            ).strip()
            if not out:
                return None, None
            parts = out.splitlines()[0].split(",")
            return float(parts[0].strip()), float(parts[1].strip())
        except Exception:
            return None, None

    def _run(self) -> None:
        self.proc.cpu_percent(interval=None)
        while not self._stop.is_set():
            try:
                cpu = self.proc.cpu_percent(interval=None)
                mem = self.proc.memory_info().rss / (1024 ** 2)
                self.cpu_samples.append(cpu)
                self.ram_samples_mb.append(mem)
                gpu_u, vram_u = self._poll_nvidia_smi()
                if gpu_u is not None:
                    self.gpu_samples.append(gpu_u)
                if vram_u is not None:
                    self.vram_smi_mb.append(vram_u)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, float]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        peak_torch_vram = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "cpu_mean_pct": round(float(np.mean(self.cpu_samples)) if self.cpu_samples else 0.0, 2),
            "cpu_peak_pct": round(float(np.max(self.cpu_samples)) if self.cpu_samples else 0.0, 2),
            "ram_peak_mb": round(float(np.max(self.ram_samples_mb)) if self.ram_samples_mb else 0.0, 2),
            "gpu_mean_pct": round(float(np.mean(self.gpu_samples)) if self.gpu_samples else 0.0, 2),
            "gpu_peak_pct": round(float(np.max(self.gpu_samples)) if self.gpu_samples else 0.0, 2),
            "vram_torch_peak_mb": round(float(peak_torch_vram), 2),
            "vram_smi_peak_mb": round(float(np.max(self.vram_smi_mb)) if self.vram_smi_mb else 0.0, 2),
        }


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 ** 2), 3)


def _compute_metrics(y_true: List[int], y_score: List[float], threshold: float) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    yp = (ys >= threshold).astype(int)

    tp = int(np.sum((yp == 1) & (yt == 1)))
    fp = int(np.sum((yp == 1) & (yt == 0)))
    tn = int(np.sum((yp == 0) & (yt == 0)))
    fn = int(np.sum((yp == 0) & (yt == 1)))

    acc = (tp + tn) / max(1, len(yt))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    auc = float(roc_auc_score(yt, ys)) if len(set(y_true)) > 1 else 0.0

    # Find best F1 threshold on this dataset for diagnostic reference
    best_thr, best_f1 = threshold, f1
    for t in np.linspace(0.1, 0.9, 81):
        p_t = (ys >= t).astype(int)
        tp_t = int(np.sum((p_t == 1) & (yt == 1)))
        fp_t = int(np.sum((p_t == 1) & (yt == 0)))
        fn_t = int(np.sum((p_t == 0) & (yt == 1)))
        pr_t = tp_t / max(1, tp_t + fp_t)
        rc_t = tp_t / max(1, tp_t + fn_t)
        f1_t = 2 * pr_t * rc_t / max(1e-9, pr_t + rc_t)
        if f1_t > best_f1:
            best_f1 = f1_t
            best_thr = float(round(t, 3))

    return {
        "threshold": threshold,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "optimal_f1": round(best_f1, 4),
        "optimal_threshold": best_thr,
    }


def _temporal_iou(gt_start: Optional[float], gt_end: Optional[float], segments: List[Dict[str, Any]]) -> Optional[float]:
    if gt_start is None or gt_end is None or not segments:
        return None
    best_iou = 0.0
    for seg in segments:
        s = float(seg.get("ref_start", 0.0))
        e = float(seg.get("ref_end", 0.0))
        inter = max(0.0, min(gt_end, e) - max(gt_start, s))
        union = max(1e-6, max(gt_end, e) - min(gt_start, s))
        best_iou = max(best_iou, inter / union)
    return round(best_iou, 4)


def run_legacy_benchmark(manifest: Dict[str, Any], run_batch: bool = False) -> Dict[str, Any]:
    from core.audio import extract_audio
    from core.similarity import calculate_overall_similarity
    from core.text import transcribe_audio
    from utils.video_utils import extract_frames, get_video_info

    tmp_root = Path(tempfile.mkdtemp(prefix="bench_legacy_"))
    frames_root = tmp_root / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)
    # Point audio cache to a clean temp dir? Legacy uses cwd/feature_cache
    legacy_cache_dir = ROOT_DIR / "feature_cache"

    processed: Dict[str, Dict[str, Any]] = {}
    extract_times: List[float] = []

    def prep_video(vpath: str) -> Dict[str, Any]:
        if vpath in processed:
            return processed[vpath]
        t0 = time.perf_counter()
        # Copy into tmp_root so legacy extract_audio puts wav in tmp_root/audio without polluting corpus
        vp = Path(vpath)
        local_vp = tmp_root / f"{vp.stem}_{abs(hash(vpath)) % 100000}{vp.suffix}"
        if not local_vp.exists():
            shutil.copy2(vp, local_vp)
        total_frames, _, _, fps = get_video_info(str(local_vp))
        duration = total_frames / max(1.0, fps)
        interval = 0.5 if duration <= 120 else 1.0
        audio_path = extract_audio(str(local_vp))
        transcript, lang = transcribe_audio(audio_path, str(local_vp), str(tmp_root))
        fdir = frames_root / local_vp.stem
        fdir.mkdir(parents=True, exist_ok=True)
        frames = extract_frames(str(local_vp), str(fdir), interval)
        dt = time.perf_counter() - t0
        extract_times.append(dt)
        data = {
            "video_path": str(local_vp),
            "audio_path": audio_path,
            "transcript": transcript,
            "frames": frames,
            "duration": duration,
            "lang": lang,
        }
        processed[vpath] = data
        return data

    mon = ResourceMonitor()
    mon.start()
    t_total_start = time.perf_counter()

    pair_results: List[Dict[str, Any]] = []
    compare_times: List[float] = []
    for p in manifest["pairs"]:
        d_ref = prep_video(p["ref"])
        d_tgt = prep_video(p["target"])
        t_c0 = time.perf_counter()
        res = calculate_overall_similarity(
            d_ref["audio_path"], d_tgt["audio_path"],
            d_ref["frames"], d_tgt["frames"],
            d_ref["transcript"], d_tgt["transcript"],
            max(d_ref["duration"], d_tgt["duration"]),
        )
        c_dt = time.perf_counter() - t_c0
        compare_times.append(c_dt)
        pair_results.append({
            "scenario": p["scenario"],
            "ref": Path(p["ref"]).name,
            "target": Path(p["target"]).name,
            "expected_match": p["expected_match"],
            "overall": round(float(res.get("overall_similarity", 0.0)), 4),
            "visual": round(float(res.get("image_similarity", 0.0)), 4),
            "audio": round(float(res.get("audio_similarity", 0.0)), 4),
            "text": round(float(res.get("text_similarity", 0.0)), 4),
            "text_meaningful": res.get("text_meaningful"),
            "compare_sec": round(c_dt, 3),
            "notes": p.get("notes", ""),
        })

    batch_stats: Dict[str, Any] = {}
    if run_batch:
        t_b0 = time.perf_counter()
        b_list = manifest["batch_corpus"]
        ref_d = prep_video(b_list[0])
        for tgt in b_list[1:]:
            tgt_d = prep_video(tgt)
            calculate_overall_similarity(
                ref_d["audio_path"], tgt_d["audio_path"],
                ref_d["frames"], tgt_d["frames"],
                ref_d["transcript"], tgt_d["transcript"],
                max(ref_d["duration"], tgt_d["duration"]),
            )
        batch_sec = time.perf_counter() - t_b0
        batch_stats = {
            "num_videos": len(b_list),
            "one_vs_n_total_sec": round(batch_sec, 2),
            "throughput_videos_per_min": round(len(b_list) / (batch_sec / 60.0), 2),
        }

    total_sec = time.perf_counter() - t_total_start
    res_mon = mon.stop()
    cache_mb = _dir_size_mb(legacy_cache_dir) + _dir_size_mb(tmp_root)
    shutil.rmtree(tmp_root, ignore_errors=True)

    return _summarize_report("legacy", pair_results, extract_times, compare_times, total_sec, res_mon, cache_mb, batch_stats)


def run_v2_benchmark(
    manifest: Dict[str, Any],
    pipeline_mode: str = "full",
    visual_model: str = "dinov2_small",
    audio_mode: str = "hybrid",
    whisper_model: str = "small",
    run_batch: bool = True,
) -> Dict[str, Any]:
    from core.pipeline import VideoSimilarityEngine

    tmp_cache = Path(tempfile.mkdtemp(prefix="bench_v2_cache_"))
    engine = VideoSimilarityEngine(
        cache_dir=tmp_cache,
        visual_model=visual_model,
        audio_mode=audio_mode,
        whisper_model=whisper_model,
    )

    mon = ResourceMonitor()
    mon.start()
    t_total_start = time.perf_counter()

    # Cold extraction + pairwise comparison
    extract_times: List[float] = []
    compare_times: List[float] = []
    seen_extract = set()
    pair_results: List[Dict[str, Any]] = []

    for p in manifest["pairs"]:
        for vp in (p["ref"], p["target"]):
            if vp not in seen_extract:
                t0 = time.perf_counter()
                engine.extract_features(vp, mode=pipeline_mode)
                extract_times.append(time.perf_counter() - t0)
                seen_extract.add(vp)

        t_c0 = time.perf_counter()
        res = engine.compare_files(p["ref"], p["target"], mode=pipeline_mode)
        c_dt = time.perf_counter() - t_c0
        compare_times.append(c_dt)

        iou = _temporal_iou(p.get("gt_ref_start"), p.get("gt_ref_end"), res.get("matched_segments", []))
        pair_results.append({
            "scenario": p["scenario"],
            "ref": Path(p["ref"]).name,
            "target": Path(p["target"]).name,
            "expected_match": p["expected_match"],
            "overall": round(float(res["overall_score"]) / 100.0, 4),
            "visual": round(float(res["visual_score"]) / 100.0, 4),
            "audio": round(float(res["audio_score"]) / 100.0, 4),
            "text": round(float(res["text_score"]) / 100.0, 4),
            "text_meaningful": res.get("text_meaningful"),
            "match_type": res.get("match_type"),
            "temporal_iou": iou,
            "compare_sec": round(c_dt, 4),
            "notes": p.get("notes", ""),
        })

    # Warm cached re-compare timing
    t_warm0 = time.perf_counter()
    for p in manifest["pairs"]:
        engine.compare_files(p["ref"], p["target"], mode=pipeline_mode)
    warm_total_sec = time.perf_counter() - t_warm0

    batch_stats: Dict[str, Any] = {}
    if run_batch:
        b_list = manifest["batch_corpus"]
        t_b0 = time.perf_counter()
        feats = [engine.extract_features(v, mode=pipeline_mode) for v in b_list]
        t_idx_end = time.perf_counter()
        # 1-vs-N
        one_vs_n = engine.compare_one_to_many(feats[0], feats[1:], mode=pipeline_mode)
        t_1n_end = time.perf_counter()
        # N x N all-pairs (435 pairs)
        all_pairs = engine.compare_all_pairs(feats, mode=pipeline_mode)
        t_nn_end = time.perf_counter()
        batch_stats = {
            "num_videos": len(b_list),
            "extract_all_sec": round(t_idx_end - t_b0, 3),
            "one_vs_n_compare_sec": round(t_1n_end - t_idx_end, 3),
            "all_pairs_compare_sec": round(t_nn_end - t_1n_end, 3),
            "total_batch_sec": round(t_nn_end - t_b0, 3),
            "throughput_videos_per_min": round(len(b_list) / max(1e-6, (t_1n_end - t_b0) / 60.0), 2),
            "one_vs_n_matches_found": sum(1 for r in one_vs_n if r["overall_score"] >= 55.0),
            "all_pairs_evaluated": len(all_pairs),
        }

    total_sec = time.perf_counter() - t_total_start
    res_mon = mon.stop()
    cache_mb = _dir_size_mb(tmp_cache)
    shutil.rmtree(tmp_cache, ignore_errors=True)

    report = _summarize_report(
        f"v2_{pipeline_mode}_{visual_model}_{audio_mode}_{whisper_model}",
        pair_results, extract_times, compare_times, total_sec, res_mon, cache_mb, batch_stats,
        warm_pair_sec=round(warm_total_sec / max(1, len(manifest["pairs"])), 4),
    )
    return report


def _summarize_report(
    engine_name: str,
    pair_results: List[Dict[str, Any]],
    extract_times: List[float],
    compare_times: List[float],
    total_sec: float,
    res_mon: Dict[str, float],
    cache_mb: float,
    batch_stats: Dict[str, Any],
    warm_pair_sec: Optional[float] = None,
) -> Dict[str, Any]:
    y_true = [1 if r["expected_match"] else 0 for r in pair_results]
    y_score = [r["overall"] for r in pair_results]
    metrics_55 = _compute_metrics(y_true, y_score, threshold=0.55)

    scenarios: Dict[str, Any] = {}
    for r in pair_results:
        sc = r["scenario"]
        scenarios.setdefault(sc, []).append(r)

    scenario_summary: Dict[str, Any] = {}
    for sc, items in scenarios.items():
        scores = [x["overall"] for x in items]
        vis = [x["visual"] for x in items]
        aud = [x["audio"] for x in items]
        txt = [x["text"] for x in items]
        ious = [x["temporal_iou"] for x in items if x.get("temporal_iou") is not None]
        passed = sum(
            1 for x in items
            if (x["overall"] >= 0.55) == x["expected_match"]
        )
        scenario_summary[sc] = {
            "count": len(items),
            "expected_match": items[0]["expected_match"],
            "pass_rate": round(passed / len(items), 4),
            "mean_overall": round(float(np.mean(scores)), 4),
            "min_overall": round(float(np.min(scores)), 4),
            "max_overall": round(float(np.max(scores)), 4),
            "mean_visual": round(float(np.mean(vis)), 4),
            "mean_audio": round(float(np.mean(aud)), 4),
            "mean_text": round(float(np.mean(txt)), 4),
            "mean_temporal_iou": round(float(np.mean(ious)), 4) if ious else None,
        }

    return {
        "engine": engine_name,
        "metrics_at_0_55": metrics_55,
        "timing": {
            "total_sec": round(total_sec, 2),
            "mean_extract_sec_per_video": round(float(np.mean(extract_times)) if extract_times else 0.0, 3),
            "mean_compare_sec_per_pair": round(float(np.mean(compare_times)) if compare_times else 0.0, 4),
            "warm_cached_sec_per_pair": warm_pair_sec,
        },
        "resources": {
            **res_mon,
            "cache_disk_mb": cache_mb,
        },
        "batch_scale": batch_stats,
        "scenarios": scenario_summary,
        "pairs": pair_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Video Similarity Benchmark Runner")
    parser.add_argument("--engine", choices=["legacy", "v2"], required=True)
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--mode", choices=["fast", "full"], default="full")
    parser.add_argument("--visual-model", default="dinov2_small")
    parser.add_argument("--audio-mode", default="hybrid")
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--batch", action="store_true", help="Run 30-video batch scale test")
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}. Run benchmarks/dataset_builder.py first.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if args.engine == "legacy":
        report = run_legacy_benchmark(manifest, run_batch=args.batch)
    else:
        report = run_v2_benchmark(
            manifest,
            pipeline_mode=args.mode,
            visual_model=args.visual_model,
            audio_mode=args.audio_mode,
            whisper_model=args.whisper_model,
            run_batch=args.batch,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    m = report["metrics_at_0_55"]
    print(f"\n=== Benchmark: {report['engine']} ===")
    print(f"Acc={m['accuracy']:.3f} Prec={m['precision']:.3f} Rec={m['recall']:.3f} F1={m['f1']:.3f} AUC={m['roc_auc']:.3f} FPR={m['fpr']:.3f} FNR={m['fnr']:.3f}")
    print(f"OptF1={m['optimal_f1']:.3f} @ {m['optimal_threshold']}")
    print(f"Timing: total={report['timing']['total_sec']}s, extract/vid={report['timing']['mean_extract_sec_per_video']}s, compare/pair={report['timing']['mean_compare_sec_per_pair']}s")
    print(f"Resources: CPU_peak={report['resources']['cpu_peak_pct']}%, RAM_peak={report['resources']['ram_peak_mb']}MB, VRAM_torch_peak={report['resources']['vram_torch_peak_mb']}MB, Cache={report['resources']['cache_disk_mb']}MB")
    if report["batch_scale"]:
        print(f"Batch: {report['batch_scale']}")


if __name__ == "__main__":
    main()
