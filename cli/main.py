"""
V2 CLI for Video Similarity Studio.

Supports local files and web URLs (YouTube, Bilibili, direct HTTP) in both
1-vs-N (`--ref` + `--comp`) and N-vs-N (`--all-pairs`) modes.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List

from backend.config import CACHE_DIR, DOWNLOADS_DIR
from core.pairs import pair_ids
from core.pipeline import VideoSimilarityEngine
from core.sources.registry import SourceRegistry
from utils.logger import logger


def _remove_download(path: str) -> None:
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("清理暫存影片失敗: %s", exc)


def _print_table(results: List[Dict[str, Any]]) -> None:
    print("\n=== 影片相似度比對結果 (V4.2 統一多模態引擎) ===")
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
    parser = argparse.ArgumentParser(description="Video Similarity Studio V4.2 CLI")
    parser.add_argument("--ref", help="參考影片路徑或網址")
    parser.add_argument("--comp", nargs="+", required=True, help="待比對影片路徑或網址列表")
    parser.add_argument("--all-pairs", action="store_true", help="啟用 N×N 批次去重比對")
    parser.add_argument("--mode", default="multimodal", help="[已棄用] 統一採用完整多模態分析 (Visual+Audio+Text)")
    parser.add_argument("--resolution", default="480p", help="網站影片下載解析度 (預設 480p)")
    parser.add_argument("--output", default=str(DOWNLOADS_DIR), help="下載暫存目錄")
    parser.add_argument("--cache", default=str(CACHE_DIR), help="特徵快取目錄")
    parser.add_argument("--keep", action="store_true", help="保留本次下載的影片（特徵快取會自動保留）")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式輸出完整結果")
    args = parser.parse_args()
    if args.mode in ("fast", "smart", "full"):
        logger.warning(f"CLI --mode '{args.mode}' 已棄用，V4.2 統一執行完整多模態分析。")

    if not args.all_pairs and not args.ref:
        parser.error("1 對多模式必須提供 --ref，或加上 --all-pairs 進行批次去重。")

    out_dir = Path(args.output)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    registry = SourceRegistry()
    engine = VideoSimilarityEngine(cache_dir=cache_dir, audio_mode="fingerprint")

    sources = ([args.ref] if args.ref else []) + list(args.comp)
    feats: Dict[str, Dict[str, Any]] = {}
    results: List[Dict[str, Any]] = []
    with ExitStack() as stack:
        if args.json:
            # Third-party downloaders sometimes print progress on stdout.
            stack.enter_context(redirect_stdout(sys.stderr))
        for src in dict.fromkeys(sources):
            acq = registry.acquire(src, out_dir, resolution=args.resolution)
            if not args.keep and not acq.from_cache and acq.metadata.source_type != "local":
                stack.callback(_remove_download, acq.file_path)
            feats[src] = engine.extract_features(
                acq.file_path,
                media_id=acq.metadata.canonical_id,
                subtitle_text=acq.subtitle_text,
                subtitle_lang=acq.subtitle_lang,
                mode="multimodal",
            )
        for ref, target in pair_ids(sources, None if args.all_pairs else args.ref):
            res = engine.compare_features(feats[ref], feats[target])
            results.append({"ref": ref, "target": target, **res})

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        _print_table(results)


if __name__ == "__main__":
    main()
