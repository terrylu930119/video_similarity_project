"""
Phase 4: Performance, Stress & Long-Running Stability Benchmark for V4.1.
Tests:
  - Short (15s), Long (180s), 1080p, 2K (2560x1440), 4K (3840x2160) clips
  - Large media library (120 items) DB query & batch N-pair comparison throughput
  - Cold vs warm cache, sequential vs 2-worker concurrent jobs
  - Repeated import/delete/re-compare cycles (RAM & VRAM leak check)
  - CPU-only fallback (CUDA_VISIBLE_DEVICES="")
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.db import Database
from backend.services.media_service import MediaService
from core.pipeline import VideoSimilarityEngine

OUT_PATH = ROOT / "benchmarks" / "independent_eval" / "v41_stress_report.json"


def _ff(args: List[str]) -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + args
    subprocess.run(cmd, check=True)


def _mem_snap() -> Dict[str, float]:
    rss = psutil.Process().memory_info().rss / (1024 * 1024)
    vram = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    vram_max = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    return {"ram_mb": round(rss, 1), "vram_mb": round(vram, 1), "vram_peak_mb": round(vram_max, 1)}


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="v41_stress_"))
    try:
        src_ref = ROOT / "benchmarks" / "corpus" / "base" / "base_00.mp4"
        if not src_ref.exists():
            raise FileNotFoundError(src_ref)

        clips: Dict[str, Path] = {}
        specs = [
            ("short_15s_480p", ["-ss", "0", "-t", "15", "-i", str(src_ref), "-vf", "scale=854:480", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"]),
            ("long_180s_480p", ["-stream_loop", "11", "-i", str(src_ref), "-t", "180", "-vf", "scale=854:480", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"]),
            ("res_1080p_15s", ["-ss", "0", "-t", "15", "-i", str(src_ref), "-vf", "scale=1920:1080", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"]),
            ("res_2k_15s", ["-ss", "0", "-t", "15", "-i", str(src_ref), "-vf", "scale=2560:1440", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"]),
            ("res_4k_15s", ["-ss", "0", "-t", "15", "-i", str(src_ref), "-vf", "scale=3840:2160", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac"]),
        ]
        for name, args in specs:
            out_p = tmp / f"{name}.mp4"
            _ff(args + [str(out_p)])
            clips[name] = out_p

        cache_dir = tmp / "cache"
        eng = VideoSimilarityEngine(cache_dir=cache_dir)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # 1. Resolution & Duration Cold/Warm extraction
        extract_bench: Dict[str, Any] = {}
        feats: Dict[str, Any] = {}
        for name, p in clips.items():
            t0 = time.perf_counter()
            feats[name] = eng.extract_features(str(p))
            cold_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            eng.extract_features(str(p))
            warm_s = time.perf_counter() - t1
            extract_bench[name] = {
                "cold_sec": round(cold_s, 3),
                "warm_ms": round(warm_s * 1000.0, 2),
                "frames": feats[name]["meta"]["num_frames"],
                **_mem_snap(),
            }
            print(f"[Stress Extract] {name}: cold={cold_s:.2f}s warm={warm_s*1000:.1f}ms", flush=True)

        # 2. Large Library DB (120 items) & Batch Comparison Throughput
        db = Database(tmp / "stress.db")
        t_db0 = time.perf_counter()
        for i in range(120):
            db.upsert_media({
                "id": f"m_{i:03d}", "source_type": "local", "source_uri": f"/tmp/v_{i}.mp4",
                "canonical_id": f"local:stress_{i}", "title": f"Stress Video {i:03d}",
                "duration": float(15 + i % 180), "status": "ready",
            })
        items_120 = db.list_media(sort_by="title", limit=200)
        db_ms = (time.perf_counter() - t_db0) * 1000.0

        # Pairwise compare throughput across 60 pairs
        latencies_ms: List[float] = []
        t_cmp0 = time.perf_counter()
        for i in range(60):
            tp0 = time.perf_counter()
            eng.compare_features(feats["short_15s_480p"], feats["res_1080p_15s"])
            latencies_ms.append((time.perf_counter() - tp0) * 1000.0)
        batch_60_sec = time.perf_counter() - t_cmp0

        # 3. Sequential vs 2-worker Concurrent extraction on same + distinct files
        t_conc0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [
                pool.submit(eng.extract_features, str(clips["short_15s_480p"]), "conc_same"),
                pool.submit(eng.extract_features, str(clips["short_15s_480p"]), "conc_same"),
                pool.submit(eng.extract_features, str(clips["res_1080p_15s"]), "conc_other"),
            ]
            for f in futs:
                f.result()
        conc_sec = time.perf_counter() - t_conc0

        # 4. Repeated import/delete/compare stability cycles (10 cycles)
        ms = MediaService(db)
        cycle_mem: List[Dict[str, float]] = []
        for cyc in range(10):
            m = ms.register_local_file(str(clips["short_15s_480p"]))
            eng.compare_features(feats["short_15s_480p"], feats["res_1080p_15s"])
            db.delete_media(m["id"])
            if cyc in (0, 4, 9):
                cycle_mem.append({"cycle": cyc + 1, **_mem_snap()})

        # 5. CPU-only fallback subprocess
        env_cpu = dict(os.environ)
        env_cpu["CUDA_VISIBLE_DEVICES"] = ""
        cpu_code = (
            "import time; from pathlib import Path; "
            "from core.pipeline import VideoSimilarityEngine; "
            f"eng=VideoSimilarityEngine(cache_dir=Path(r'{tmp / 'cpu_cache'}')); "
            "t0=time.perf_counter(); "
            f"f1=eng.extract_features(r'{clips['short_15s_480p']}'); "
            "r=eng.compare_features(f1, f1); "
            "print(f'{time.perf_counter()-t0:.3f},{r[\"overall_score\"]}')"
        )
        cpu_res = subprocess.run([sys.executable, "-c", cpu_code], env=env_cpu, capture_output=True, text=True, check=True)
        cpu_sec, cpu_score = cpu_res.stdout.strip().splitlines()[-1].split(",")

        report = {
            "extract_resolutions_and_durations": extract_bench,
            "db_120_insert_query_ms": round(db_ms, 2),
            "db_120_count": len(items_120),
            "compare_60_pairs_sec": round(batch_60_sec, 3),
            "compare_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
            "compare_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            "concurrent_2worker_sec": round(conc_sec, 3),
            "stability_10_cycles_mem": cycle_mem,
            "cpu_only_fallback": {"cold_15s_sec": float(cpu_sec), "overall_score": float(cpu_score)},
            "cache_disk_mb": eng.cache.total_size_mb(),
        }
        OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
