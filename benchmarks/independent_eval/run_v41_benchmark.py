"""
Reusable V4.1 Champion Benchmark Runner.
Runs Frozen V4.1 (and optional V4-Base comparison) against any manifest.json + ground_truth.json,
writing raw predictions, CSVs, and telemetry into `.local_data/research_runs/v41` (Git-ignored).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.pipeline import VideoSimilarityEngine

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_DIR = ROOT / ".local_data" / "research_runs" / "v41"


class ResourceMonitor:
    def __init__(self) -> None:
        self._stop = False
        self.cpu_pct: List[float] = []
        self.ram_mb: List[float] = []
        self.vram_mb: List[float] = []
        self._proc = psutil.Process()
        self._th = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        psutil.cpu_percent(interval=None)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._th.start()

    def _run(self) -> None:
        while not self._stop:
            self.cpu_pct.append(psutil.cpu_percent(interval=0.25))
            self.ram_mb.append(self._proc.memory_info().rss / (1024 * 1024))
            if torch.cuda.is_available():
                self.vram_mb.append(torch.cuda.memory_allocated() / (1024 * 1024))

    def stop(self) -> Dict[str, Any]:
        self._stop = True
        self._th.join(timeout=2.0)
        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024 * 1024)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "mean_cpu_pct": round(float(np.mean(self.cpu_pct)) if self.cpu_pct else 0.0, 2),
            "peak_ram_mb": round(max(self.ram_mb) if self.ram_mb else 0.0, 1),
            "peak_vram_mb": round(float(peak_vram), 1),
        }


def run_suite(
    manifest_path: Path,
    cache_dir: Path,
    tag: str,
    compare_kwargs: Dict[str, Any],
    measure_cold_and_warm: bool = False,
    out_dir: Path = DEFAULT_RAW_DIR,
) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest["cases"]

    if measure_cold_and_warm and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    engine = VideoSimilarityEngine(cache_dir=cache_dir)
    mon = ResourceMonitor()
    mon.start()

    feats: Dict[tuple[str, str], Dict[str, Any]] = {}
    t_ext0 = time.perf_counter()
    for c in cases:
        for side in ("ref", "target"):
            info = c[side]
            key = (info["path"], info.get("subtitle_text") or "")
            if key not in feats:
                feats[key] = engine.extract_features(
                    info["path"],
                    subtitle_text=info.get("subtitle_text"),
                    subtitle_lang=info.get("subtitle_lang"),
                )
    t_extract = time.perf_counter() - t_ext0

    preds: List[Dict[str, Any]] = []
    pair_latencies: List[float] = []
    t_cmp0 = time.perf_counter()
    for c in cases:
        f1 = feats[(c["ref"]["path"], c["ref"].get("subtitle_text") or "")]
        f2 = feats[(c["target"]["path"], c["target"].get("subtitle_text") or "")]
        tp0 = time.perf_counter()
        res = engine.compare_features(f1, f2, **compare_kwargs)
        dt = time.perf_counter() - tp0
        res["case_id"] = c["case_id"]
        res["elapsed_sec"] = round(dt, 4)
        preds.append(res)
        pair_latencies.append(dt)
    t_compare = time.perf_counter() - t_cmp0
    res_mon = mon.stop()

    warm_total_sec = None
    if measure_cold_and_warm:
        tw0 = time.perf_counter()
        for c in cases:
            f1 = engine.extract_features(c["ref"]["path"], subtitle_text=c["ref"].get("subtitle_text"), subtitle_lang=c["ref"].get("subtitle_lang"))
            f2 = engine.extract_features(c["target"]["path"], subtitle_text=c["target"].get("subtitle_text"), subtitle_lang=c["target"].get("subtitle_lang"))
            engine.compare_features(f1, f2, **compare_kwargs)
        warm_total_sec = round(time.perf_counter() - tw0, 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_file = out_dir / f"{tag}_predictions_multimodal.json"
    pred_file.write_text(
        json.dumps({"mode": "multimodal", "predictions": preds}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    perf = {
        "tag": tag,
        "cases": len(cases),
        "unique_items": len(feats),
        "extract_sec": round(t_extract, 3),
        "compare_sec": round(t_compare, 3),
        "cold_total_sec": round(t_extract + t_compare, 3),
        "warm_total_sec": warm_total_sec,
        "p50_compare_ms": round(float(np.percentile(pair_latencies, 50)) * 1000.0, 2) if pair_latencies else 0.0,
        "p95_compare_ms": round(float(np.percentile(pair_latencies, 95)) * 1000.0, 2) if pair_latencies else 0.0,
        **res_mon,
    }
    (out_dir / f"{tag}_perf_multimodal.json").write_text(json.dumps(perf, indent=2), encoding="utf-8")
    print(f"[{tag}] cold={perf['cold_total_sec']}s warm={warm_total_sec}s p50={perf['p50_compare_ms']}ms "
          f"RAM={perf['peak_ram_mb']}MB VRAM={perf['peak_vram_mb']}MB -> {out_dir}", flush=True)
    return perf


def _run_eval(manifest_path: Path, gt_path: Path, pred_file: Path, prefix: str, out_dir: Path) -> None:
    cmd = [
        sys.executable, str(EVAL_DIR / "evaluate.py"),
        "--manifest", str(manifest_path),
        "--gt", str(gt_path),
        "--pred-fast", str(pred_file),
        "--pred-full", str(pred_file),
        "--out-dir", str(out_dir),
        "--out-prefix", f"{prefix}_",
        "--no-charts",
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run V4.1 Benchmark on a manifest.json + ground_truth.json")
    ap.add_argument("--manifest", type=Path, required=True, help="Path to manifest.json")
    ap.add_argument("--gt", type=Path, required=True, help="Path to ground_truth.json")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RAW_DIR, help="Output dir for raw predictions & CSVs (Git-ignored)")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / ".local_data" / "research_runs" / "cache_v41")
    ap.add_argument("--cold-warm", action="store_true", help="Clear cache first and measure both cold and warm passes")
    ap.add_argument("--with-v4base", action="store_true", help="Also run V4-Base for comparison")
    args = ap.parse_args()

    if args.with_v4base:
        run_suite(
            args.manifest, args.cache_dir, "v4base",
            dict(chamfer_mode="sym", geometry_mode="off", text_v41_matching=False, audio_pitch_shift=False),
            measure_cold_and_warm=args.cold_warm, out_dir=args.out_dir,
        )
        _run_eval(args.manifest, args.gt, args.out_dir / "v4base_predictions_multimodal.json", "v4base", args.out_dir)

    run_suite(
        args.manifest, args.cache_dir, "v41",
        dict(chamfer_mode="sym", geometry_mode="off", text_v41_matching=True, audio_pitch_shift=True),
        measure_cold_and_warm=args.cold_warm, out_dir=args.out_dir,
    )
    _run_eval(args.manifest, args.gt, args.out_dir / "v41_predictions_multimodal.json", "v41", args.out_dir)


if __name__ == "__main__":
    main()
