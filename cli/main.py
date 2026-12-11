"""
V2 CLI for Video Similarity Studio.

Supports local files and web URLs (YouTube, Bilibili, direct HTTP) in both
1-vs-N (`--ref` + `--comp`) and N-vs-N (`--all-pairs`) modes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

from backend.config import CACHE_DIR, DOWNLOADS_DIR
from core.pipeline import VideoSimilarityEngine
from core.sources.registry import SourceRegistry
from utils.logger import logger


def _acquire_all(
    sources: List[str],
    registry: SourceRegistry,
    downloads_dir: Path,
    resolution: str,
) -> Dict[str, Any]:
    acquired: Dict[str, Any] = {}
    for src in sources:
        if src in acquired:
            continue
        acq = registry.acquire(src, downloads_dir, resolution=resolution)
        acquired[src] = acq
    return acquired


def _print_table(results: List[Dict[str, Any]]) -> None:
    print("\n=== 影片相似度比對結果 (V4.1 統一多模態引擎) ===")
    print("-" * 116)
    print(f"{'參考來源':<28} {'目標來源':<28} {'綜合':>7} {'視覺':>7} {'音訊':>7} {'文本':>7} {'判定':<16}")
    print("-" * 116)
    for r in results:
        ref_s = Path(r["ref"]).name[:26] if Path(r["ref"]).exists() else r["ref"][:26]
        tgt_s = Path(r["target"]).name[:26] if Path(r["target"]).exists() else r["target"][:26]
        mods = r.get("modalities") or {}
        a_mod = mods.get("audio") or {}
        t_mod = mods.get("text") or {}
        aud_s = f"{r['audio_score']:6.1f}%" if (a_mod.get("available", r.get("audio_available", True)) and a_mod.get("score") is not None) else "   -- "
        txt_s = f"{r['text_score']:6.1f}%" if (t_mod.get("available", r.get("text_meaningful", False)) and t_mod.get("score") is not None) else "   -- "
        print(
            f"{ref_s:<28} {tgt_s:<28} "
            f"{r['overall_score']:6.1f}% {r['visual_score']:6.1f}% "
            f"{aud_s:>7} {txt_s:>7} {r['match_type']:<16}"
        )
    print("-" * 116)


def main() -> None:
    parser = argparse.ArgumentParser(description="Video Similarity Studio V4.1 CLI")
    parser.add_argument("--ref", help="參考影片路徑或網址")
    parser.add_argument("--comp", nargs="+", required=True, help="待比對影片路徑或網址列表")
    parser.add_argument("--all-pairs", action="store_true", help="啟用 N×N 批次去重比對")
    parser.add_argument("--mode", default="multimodal", help="[已棄用] 統一採用完整多模態分析 (Visual+Audio+Text)")
    parser.add_argument("--resolution", default="480p", help="網站影片下載解析度 (預設 480p)")
    parser.add_argument("--output", default=str(DOWNLOADS_DIR), help="下載暫存目錄")
    parser.add_argument("--cache", default=str(CACHE_DIR), help="特徵快取目錄")
    parser.add_argument("--keep", action="store_true", help="保留下載與快取檔案")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式輸出完整結果")
    args = parser.parse_args()
    if args.mode in ("fast", "smart", "full"):
        logger.warning(f"CLI --mode '{args.mode}' 已棄用，V4.1 統一執行完整多模態分析。")

    if not args.all_pairs and not args.ref:
        parser.error("1 對多模式必須提供 --ref，或加上 --all-pairs 進行批次去重。")

    out_dir = Path(args.output)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    registry = SourceRegistry()
    engine = VideoSimilarityEngine(cache_dir=cache_dir, audio_mode="fingerprint")

    sources = ([args.ref] if args.ref else []) + list(args.comp)
    acquired = _acquire_all(sources, registry, out_dir, args.resolution)

    feats: Dict[str, Dict[str, Any]] = {}
    for src, acq in acquired.items():
        feats[src] = engine.extract_features(
            acq.file_path,
            media_id=acq.metadata.canonical_id,
            subtitle_text=acq.subtitle_text,
            subtitle_lang=acq.subtitle_lang,
            mode="multimodal",
        )

    results: List[Dict[str, Any]] = []
    if args.all_pairs:
        uniq = list(dict.fromkeys(sources))
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                res = engine.compare_features(feats[uniq[i]], feats[uniq[j]], mode="multimodal")
                results.append({"ref": uniq[i], "target": uniq[j], **res})
    else:
        for tgt in args.comp:
            res = engine.compare_features(feats[args.ref], feats[tgt], mode="multimodal")
            results.append({"ref": args.ref, "target": tgt, **res})

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        _print_table(results)

    if not args.keep:
        for acq in acquired.values():
            if not acq.from_cache and acq.metadata.source_type != "local":
                try:
                    Path(acq.file_path).unlink(missing_ok=True)
                except Exception as e:
                    logger.warning(f"清理暫存影片失敗: {e}")


if __name__ == "__main__":
    main()
