"""
Step 5 of Independent Benchmark: Compute all detection, cluster-bootstrap 95% CI,
temporal localization (including official VCSL metric.py), performance/resource metrics,
error analysis catalog, 4 matplotlib charts, CSV exports, and Traditional Chinese REPORT.md.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EVAL_DIR = Path(__file__).resolve().parent
EVAL_DATA = ROOT / ".local_data" / "indep_eval"
CHARTS_DIR = EVAL_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans", "Arial"]


def _load_vcsl_metric():
    p = EVAL_DATA / "meta" / "vcsl_metric.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("vcsl_metric", str(p))
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return None


def _binary_metrics(y_true: List[bool], y_pred: List[bool], y_score: List[float]) -> Dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if (not yt) and yp)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if (not yt) and (not yp))
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt and (not yp))

    acc = (tp + tn) / n
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    bal_acc = 0.5 * (tpr + tnr)
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    rec = tpr
    f1 = 2 * prec * rec / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / max(1, fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / max(1, fn + tp) if (fn + tp) > 0 else 0.0

    roc_auc = None
    pr_auc = None
    if len(set(y_true)) == 2:
        try:
            roc_auc = round(float(roc_auc_score(y_true, y_score)), 4)
            pr_auc = round(float(average_precision_score(y_true, y_score)), 4)
        except Exception:
            pass

    return {
        "n": n,
        "pos": sum(1 for y in y_true if y),
        "neg": sum(1 for y in y_true if not y),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def _cluster_bootstrap_ci(
    rows: List[Dict[str, Any]],
    y_true_key: str,
    y_pred_key: str,
    n_boot: int = 1000,
    seed: int = 20261211,
) -> Dict[str, List[float]]:
    """Clustered bootstrap 95% CI grouped by source_cluster to account for shared-source correlation."""
    clusters: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        clusters[r.get("source_cluster") or r["case_id"]].append(r)
    keys = list(clusters.keys())
    if len(keys) < 3:
        return {}
    rng = random.Random(seed)
    accs, f1s, fprs, recs = [], [], [], []
    for _ in range(n_boot):
        sampled_keys = rng.choices(keys, k=len(keys))
        sample = [r for k in sampled_keys for r in clusters[k]]
        yt = [bool(r[y_true_key]) for r in sample]
        yp = [bool(r[y_pred_key]) for r in sample]
        tp = sum(1 for a, b in zip(yt, yp) if a and b)
        fp = sum(1 for a, b in zip(yt, yp) if (not a) and b)
        tn = sum(1 for a, b in zip(yt, yp) if (not a) and (not b))
        fn = sum(1 for a, b in zip(yt, yp) if a and (not b))
        accs.append((tp + tn) / max(1, len(sample)))
        p = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
        rc = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * p * rc / max(1e-9, p + rc) if (p + rc) > 0 else 0.0)
        recs.append(rc)
        if (fp + tn) > 0:
            fprs.append(fp / (fp + tn))

    def ci(arr: List[float]) -> List[float]:
        if not arr:
            return [0.0, 0.0]
        a = np.sort(arr)
        return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]

    return {"accuracy_95ci": ci(accs), "f1_95ci": ci(f1s), "recall_95ci": ci(recs), "fpr_95ci": ci(fprs)}


def _interval_iou_1d(segs_a: List[Tuple[float, float]], segs_b: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    """Compute union 1D IoU, union precision (fraction of A inside B), and union recall (fraction of B inside A)."""
    def merge(iv):
        iv = sorted((min(s, e), max(s, e)) for s, e in iv if e > s)
        out = []
        for s, e in iv:
            if not out or s > out[-1][1]:
                out.append([s, e])
            else:
                out[-1][1] = max(out[-1][1], e)
        return out

    ma, mb = merge(segs_a), merge(segs_b)
    len_a = sum(e - s for s, e in ma)
    len_b = sum(e - s for s, e in mb)
    inter = 0.0
    for sa, ea in ma:
        for sb, eb in mb:
            ov = min(ea, eb) - max(sa, sb)
            if ov > 0:
                inter += ov
    union = len_a + len_b - inter
    iou = inter / union if union > 0 else (1.0 if len_a == 0 and len_b == 0 else 0.0)
    prec = inter / len_a if len_a > 0 else 0.0
    rec = inter / len_b if len_b > 0 else 0.0
    return iou, prec, rec


def _pair_iou_2d(pred_segs: List[Dict[str, Any]], gt_segs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate 1D ref/target IoU, 2D box IoU, start/end MAE, and multi-segment miss rate."""
    if not gt_segs:
        return {}
    ref_p = [(float(s["ref_start"]), float(s["ref_end"])) for s in pred_segs]
    ref_g = [(float(s["ref_start"]), float(s["ref_end"])) for s in gt_segs]
    tgt_p = [(float(s["target_start"]), float(s["target_end"])) for s in pred_segs]
    tgt_g = [(float(s["target_start"]), float(s["target_end"])) for s in gt_segs]

    riou, rprec, rrec = _interval_iou_1d(ref_p, ref_g)
    tiou, tprec, trec = _interval_iou_1d(tgt_p, tgt_g)
    mean_iou = 0.5 * (riou + tiou)

    # Best-match start/end error per GT segment
    start_errs, end_errs = [], []
    gt_hits_03 = 0
    for gs in gt_segs:
        best_i = 0.0
        best_ps = None
        for ps in pred_segs:
            i_r, _, _ = _interval_iou_1d([(ps["ref_start"], ps["ref_end"])], [(gs["ref_start"], gs["ref_end"])])
            i_t, _, _ = _interval_iou_1d([(ps["target_start"], ps["target_end"])], [(gs["target_start"], gs["target_end"])])
            i2 = 0.5 * (i_r + i_t)
            if i2 > best_i:
                best_i = i2
                best_ps = ps
        if best_i >= 0.30:
            gt_hits_03 += 1
        if best_ps is not None:
            start_errs.append(0.5 * (abs(best_ps["ref_start"] - gs["ref_start"]) + abs(best_ps["target_start"] - gs["target_start"])))
            end_errs.append(0.5 * (abs(best_ps["ref_end"] - gs["ref_end"]) + abs(best_ps["target_end"] - gs["target_end"])))

    pred_hits_03 = 0
    for ps in pred_segs:
        best_i = 0.0
        for gs in gt_segs:
            i_r, _, _ = _interval_iou_1d([(ps["ref_start"], ps["ref_end"])], [(gs["ref_start"], gs["ref_end"])])
            i_t, _, _ = _interval_iou_1d([(ps["target_start"], ps["target_end"])], [(gs["target_start"], gs["target_end"])])
            best_i = max(best_i, 0.5 * (i_r + i_t))
        if best_i >= 0.30:
            pred_hits_03 += 1

    return {
        "ref_iou": round(riou, 4),
        "tgt_iou": round(tiou, 4),
        "mean_iou": round(mean_iou, 4),
        "non_overlap_fp_rate": round(1.0 - 0.5 * (rprec + tprec), 4) if pred_segs else 0.0,
        "gt_seg_count": len(gt_segs),
        "gt_seg_hits_03": gt_hits_03,
        "pred_seg_hits_03": pred_hits_03,
        "pred_seg_count": len(pred_segs),
        "start_mae": round(float(np.mean(start_errs)), 3) if start_errs else None,
        "end_mae": round(float(np.mean(end_errs)), 3) if end_errs else None,
    }


def _perf_stats(arr: List[float]) -> Dict[str, float]:
    if not arr:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    a = np.array(arr, dtype=np.float64)
    return {
        "mean": round(float(np.mean(a)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
    }


def _build_rows(manifest: Dict[str, Any], gt: Dict[str, Any], preds_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    pmap = {p["case_id"]: p for p in preds_obj["predictions"]}
    mmap = {m["case_id"]: m for m in manifest["cases"]}
    rows = []
    for g in gt["cases"]:
        cid = g["case_id"]
        p = pmap.get(cid, {})
        m = mmap[cid]
        overall = float(p.get("overall_score", 0.0))
        vis = float(p.get("visual_score", 0.0))
        aud = float(p.get("audio_score", 0.0))
        txt = float(p.get("text_score", 0.0))
        mtype = p.get("match_type", "different")

        # Product predictions separated cleanly by modality:
        pred_overall = mtype != "different"  # overall_score >= 60.0
        # Visual duplicate prediction: visual_score >= 55 or visual-based match_type (not audio/text-only)
        pred_visual = (vis >= 55.0) or (pred_overall and mtype not in ("audio_match_only", "text_match_only"))
        pred_audio = aud >= 60.0
        mods = p.get("modalities") or {}
        t_mod = mods.get("text") or {}
        a_mod = mods.get("audio") or {}
        t_rel = t_mod.get("relation")
        pred_text = (t_rel in ("verbatim_overlap", "cross_lingual_match")) if t_rel is not None else (txt >= 60.0)

        # Expected vs predicted coverage
        ref_dur = max(0.1, float(m["ref"]["duration"]))
        tgt_dur = max(0.1, float(m["target"]["duration"]))
        gt_segs = g.get("gt_segments") or []
        gt_segs_clamped = []
        for s in gt_segs:
            rs, re = float(s["ref_start"]), min(float(s["ref_end"]), ref_dur)
            ts, te = float(s["target_start"]), min(float(s["target_end"]), tgt_dur)
            if re > rs and te > ts:
                gt_segs_clamped.append({"ref_start": rs, "ref_end": re, "target_start": ts, "target_end": te})
        if gt_segs:
            _, _, r_cov_gt = _interval_iou_1d([], [(s["ref_start"], s["ref_end"]) for s in gt_segs])
            gt_ref_cov = min(1.0, sum(s["ref_end"] - s["ref_start"] for s in gt_segs) / ref_dur)
            gt_tgt_cov = min(1.0, sum(s["target_end"] - s["target_start"] for s in gt_segs) / tgt_dur)
        else:
            gt_ref_cov = 1.0 if g["gt_visual_dup"] else 0.0
            gt_tgt_cov = 1.0 if g["gt_visual_dup"] else 0.0

        pred_segs = p.get("matched_segments") or []
        loc = _pair_iou_2d(pred_segs, gt_segs) if gt_segs else {}
        loc_clamped = _pair_iou_2d(pred_segs, gt_segs_clamped) if gt_segs_clamped else loc
        e2e_segs = pred_segs if pred_overall else []
        loc_e2e = _pair_iou_2d(e2e_segs, gt_segs) if gt_segs else {}

        gt_aud_segs = g.get("gt_audio_segments") or []
        aud_pred_segs = a_mod.get("matched_segments") or []
        loc_audio = _pair_iou_2d(aud_pred_segs, gt_aud_segs) if gt_aud_segs else {}

        gt_txt_segs = g.get("gt_text_segments") or []
        txt_pred_segs = t_mod.get("matched_segments") or []
        loc_text = _pair_iou_2d(txt_pred_segs, gt_txt_segs) if gt_txt_segs else {}

        rows.append({
            **g,
            "ref_duration": ref_dur,
            "target_duration": tgt_dur,
            "transform": m.get("transform", ""),
            "overall_score": overall,
            "visual_score": vis,
            "audio_score": aud,
            "text_score": txt,
            "match_type": mtype,
            "pred_overall": pred_overall,
            "pred_visual": pred_visual,
            "pred_audio": pred_audio,
            "pred_text": pred_text,
            "text_relation_pred": t_rel,
            "coverage_ref": float(p.get("coverage_ref", 0.0)),
            "coverage_target": float(p.get("coverage_target", 0.0)),
            "gt_ref_cov": round(gt_ref_cov, 4),
            "gt_tgt_cov": round(gt_tgt_cov, 4),
            "cov_err": round(0.5 * (abs(float(p.get("coverage_ref", 0.0)) - gt_ref_cov) + abs(float(p.get("coverage_target", 0.0)) - gt_tgt_cov)), 4) if gt_segs else None,
            "matched_segments": pred_segs,
            "gt_segments_clamped": gt_segs_clamped,
            "text_status": p.get("text_status", ""),
            "loc": loc,
            "loc_clamped": loc_clamped,
            "loc_e2e": loc_e2e,
            "loc_audio": loc_audio,
            "loc_text": loc_text,
        })
    return rows


def _agg_localization(rows: List[Dict[str, Any]], loc_key: str = "loc", gt_key: str = "gt_segments") -> Dict[str, Any]:
    loc_rows = [r for r in rows if r.get(loc_key)]
    ious = [r[loc_key]["mean_iou"] for r in loc_rows]
    seg_hits = sum(r[loc_key]["gt_seg_hits_03"] for r in loc_rows)
    pred_hits = sum(r[loc_key]["pred_seg_hits_03"] for r in loc_rows)
    seg_total = sum(r[loc_key]["gt_seg_count"] for r in loc_rows)
    pred_total = sum(r[loc_key]["pred_seg_count"] for r in loc_rows)
    multi_rows = [r for r in loc_rows if r[loc_key]["gt_seg_count"] >= 2]
    multi_hits = sum(r[loc_key]["gt_seg_hits_03"] for r in multi_rows)
    multi_tot = sum(r[loc_key]["gt_seg_count"] for r in multi_rows)
    s_errs = [r[loc_key]["start_mae"] for r in loc_rows if r[loc_key]["start_mae"] is not None]
    e_errs = [r[loc_key]["end_mae"] for r in loc_rows if r[loc_key]["end_mae"] is not None]
    cov_errs = [r["cov_err"] for r in loc_rows if r["cov_err"] is not None]
    non_ov_fp = [r[loc_key]["non_overlap_fp_rate"] for r in loc_rows if r[loc_key]["pred_seg_count"] > 0]

    seg_rec = seg_hits / max(1, seg_total)
    seg_prec = pred_hits / max(1, pred_total) if pred_total > 0 else 0.0
    seg_f1 = 2 * seg_prec * seg_rec / max(1e-9, seg_prec + seg_rec) if (seg_prec + seg_rec) > 0 else 0.0

    dur_buckets = defaultdict(list)
    for r in loc_rows:
        gt_list = r.get(gt_key) or r.get("gt_segments") or []
        if not gt_list:
            continue
        g_dur = min(s["ref_end"] - s["ref_start"] for s in gt_list)
        if g_dur <= 5.5:
            b = "3-5s"
        elif g_dur <= 16.0:
            b = "6-15s"
        elif g_dur <= 31.0:
            b = "16-30s"
        else:
            b = ">30s"
        dur_buckets[b].append(r)
    by_duration = {}
    for b, lst in sorted(dur_buckets.items()):
        by_duration[b] = {
            "n": len(lst),
            "recall": round(sum(1 for r in lst if r["pred_overall"]) / len(lst), 4),
            "mean_iou": round(float(np.mean([r[loc_key]["mean_iou"] for r in lst])), 4),
            "iou_ge_05_rate": round(sum(1 for r in lst if r[loc_key]["mean_iou"] >= 0.5) / len(lst), 4),
        }

    return {
        "n_cases": len(loc_rows),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "median_iou": round(float(np.median(ious)), 4) if ious else 0.0,
        "iou_ge_03_rate": round(sum(1 for x in ious if x >= 0.3) / max(1, len(ious)), 4),
        "iou_ge_05_rate": round(sum(1 for x in ious if x >= 0.5) / max(1, len(ious)), 4),
        "seg_precision_03": round(seg_prec, 4),
        "seg_recall_03": round(seg_rec, 4),
        "seg_f1_03": round(seg_f1, 4),
        "start_mae_sec": round(float(np.mean(s_errs)), 3) if s_errs else None,
        "start_median_sec": round(float(np.median(s_errs)), 3) if s_errs else None,
        "end_mae_sec": round(float(np.mean(e_errs)), 3) if e_errs else None,
        "end_median_sec": round(float(np.median(e_errs)), 3) if e_errs else None,
        "coverage_mae": round(float(np.mean(cov_errs)), 4) if cov_errs else None,
        "multi_seg_miss_rate": round(1.0 - (multi_hits / max(1, multi_tot)), 4) if multi_tot else None,
        "non_overlap_fp_rate": round(float(np.mean(non_ov_fp)), 4) if non_ov_fp else None,
        "by_duration": by_duration,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=EVAL_DIR / "manifest.json")
    parser.add_argument("--gt", type=Path, default=EVAL_DIR / "ground_truth.json")
    parser.add_argument("--pred-fast", type=Path, default=EVAL_DIR / "predictions_fast.json")
    parser.add_argument("--pred-full", type=Path, default=EVAL_DIR / "predictions_full.json")
    parser.add_argument("--pred-smart", type=Path, default=None)
    parser.add_argument("--perf-fast", type=Path, default=EVAL_DIR / "perf_fast.json")
    parser.add_argument("--perf-full", type=Path, default=EVAL_DIR / "perf_full.json")
    parser.add_argument("--perf-smart", type=Path, default=None)
    parser.add_argument("--run-meta", type=Path, default=EVAL_DIR / "run_meta.json")
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--out-prefix", type=str, default="")
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.out_prefix

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    gt = json.loads(args.gt.read_text(encoding="utf-8"))
    p_fast = json.loads(args.pred_fast.read_text(encoding="utf-8"))
    p_full = json.loads(args.pred_full.read_text(encoding="utf-8"))
    p_smart = json.loads(args.pred_smart.read_text(encoding="utf-8")) if args.pred_smart and args.pred_smart.exists() else None
    perf_fast = json.loads(args.perf_fast.read_text(encoding="utf-8")) if args.perf_fast.exists() else {}
    perf_full = json.loads(args.perf_full.read_text(encoding="utf-8")) if args.perf_full.exists() else {}
    perf_smart = json.loads(args.perf_smart.read_text(encoding="utf-8")) if args.perf_smart and args.perf_smart.exists() else None
    run_meta = json.loads(args.run_meta.read_text(encoding="utf-8")) if args.run_meta.exists() else {}

    rows_fast = _build_rows(manifest, gt, p_fast)
    rows_full = _build_rows(manifest, gt, p_full)
    rows_smart = _build_rows(manifest, gt, p_smart) if p_smart else None

    def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        overall_m = _binary_metrics(
            [r["gt_overall_dup"] for r in rows],
            [r["pred_overall"] for r in rows],
            [r["overall_score"] / 100.0 for r in rows],
        )
        overall_ci = _cluster_bootstrap_ci(rows, "gt_overall_dup", "pred_overall")

        visual_m = _binary_metrics(
            [r["gt_visual_dup"] for r in rows],
            [r["pred_visual"] for r in rows],
            [r["visual_score"] / 100.0 for r in rows],
        )
        aud_rows = [r for r in rows if r.get("gt_audio_dup") is not None]
        audio_m = _binary_metrics(
            [bool(r["gt_audio_dup"]) for r in aud_rows],
            [r["pred_audio"] for r in aud_rows],
            [r["audio_score"] / 100.0 for r in aud_rows],
        )
        audio_m["unknown_excluded"] = len(rows) - len(aud_rows)

        txt_rows = [r for r in rows if r.get("gt_text_dup") is not None]
        text_m = _binary_metrics(
            [bool(r["gt_text_dup"]) for r in txt_rows],
            [bool(r["pred_text"]) for r in txt_rows],
            [r["text_score"] / 100.0 for r in txt_rows],
        )
        text_m["unknown_excluded"] = len(rows) - len(txt_rows)
        rel_rows = [r for r in rows if r.get("gt_text_relation") is not None and r.get("text_relation_pred") is not None]
        text_relation_acc = round(sum(1 for r in rel_rows if r["text_relation_pred"] == r["gt_text_relation"]) / len(rel_rows), 4) if rel_rows else None

        # By suite
        by_suite: Dict[str, Any] = {}
        for s in sorted({r["suite"] for r in rows}):
            sub = [r for r in rows if r["suite"] == s]
            by_suite[s] = {
                "overall": _binary_metrics([r["gt_overall_dup"] for r in sub], [r["pred_overall"] for r in sub], [r["overall_score"] / 100.0 for r in sub]),
                "visual": _binary_metrics([r["gt_visual_dup"] for r in sub], [r["pred_visual"] for r in sub], [r["visual_score"] / 100.0 for r in sub]),
            }

        localization = _agg_localization(rows, "loc")
        localization_clamped = _agg_localization(rows, "loc_clamped")
        e2e_localization = _agg_localization(rows, "loc_e2e")
        ts_verified_rows = [r for r in rows if r.get("timestamp_verified", True)]
        localization_ts_verified = _agg_localization(ts_verified_rows, "loc_e2e")

        # Official VCSL metric.py evaluation (raw & duration-clamped)
        vcsl_mod = _load_vcsl_metric()
        vcsl_official = {}
        vcsl_clamped_official = {}
        vcsl_pos = [r for r in rows if r["suite"] == "real_vcsl" and r["gt_visual_dup"]]
        if vcsl_mod and vcsl_pos:
            precs, recs, cprecs, crecs = [], [], [], []
            for r in vcsl_pos:
                pb = np.array([[s["ref_start"], s["target_start"], s["ref_end"], s["target_end"]] for s in r["matched_segments"]], dtype=np.float32) if r["matched_segments"] else np.empty((0, 4), dtype=np.float32)
                gb = np.array([[s["ref_start"], s["target_start"], s["ref_end"], s["target_end"]] for s in r["gt_segments"]], dtype=np.float32)
                res_v = vcsl_mod.precision_recall(pb, gb)
                precs.append(float(res_v["precision"]))
                recs.append(float(res_v["recall"]))
                cb_segs = r.get("gt_segments_clamped") or r["gt_segments"]
                cb = np.array([[s["ref_start"], s["target_start"], s["ref_end"], s["target_end"]] for s in cb_segs], dtype=np.float32)
                res_c = vcsl_mod.precision_recall(pb, cb)
                cprecs.append(float(res_c["precision"]))
                crecs.append(float(res_c["recall"]))
            mp, mr = float(np.mean(precs)), float(np.mean(recs))
            mf1 = 2 * mp * mr / max(1e-9, mp + mr) if (mp + mr) > 0 else 0.0
            vcsl_official = {"n_pos": len(vcsl_pos), "vcsl_seg_precision": round(mp, 4), "vcsl_seg_recall": round(mr, 4), "vcsl_seg_f1": round(mf1, 4)}
            cmp, cmr = float(np.mean(cprecs)), float(np.mean(crecs))
            cmf1 = 2 * cmp * cmr / max(1e-9, cmp + cmr) if (cmp + cmr) > 0 else 0.0
            vcsl_clamped_official = {"n_pos": len(vcsl_pos), "vcsl_seg_precision": round(cmp, 4), "vcsl_seg_recall": round(cmr, 4), "vcsl_seg_f1": round(cmf1, 4)}

        return {
            "overall": overall_m,
            "overall_95ci": overall_ci,
            "visual_only": visual_m,
            "audio_only": audio_m,
            "text_only": text_m,
            "text_relation_acc": text_relation_acc,
            "by_suite": by_suite,
            "localization": localization,
            "localization_clamped": localization_clamped,
            "e2e_localization": e2e_localization,
            "localization_ts_verified": localization_ts_verified,
            "audio_localization": _agg_localization(rows, "loc_audio", gt_key="gt_audio_segments"),
            "text_localization": _agg_localization(rows, "loc_text", gt_key="gt_text_segments"),
            "vcsl_official": vcsl_official,
            "vcsl_clamped_official": vcsl_clamped_official,
        }

    sum_fast = summarize_rows(rows_fast)
    sum_full = summarize_rows(rows_full)
    sum_smart = summarize_rows(rows_smart) if rows_smart else None

    # Error analysis catalog
    errors: List[Dict[str, Any]] = []
    full_map = {r["case_id"]: r for r in rows_full}
    for rf in rows_fast:
        rl = full_map[rf["case_id"]]
        cid = rf["case_id"]
        # Check FP/FN in either Fast or Full, plus localization failures & disagreements
        err_types = []
        if rf["pred_overall"] != rf["gt_overall_dup"]:
            err_types.append("fast_" + ("FP" if rf["pred_overall"] else "FN"))
        if rl["pred_overall"] != rl["gt_overall_dup"]:
            err_types.append("full_" + ("FP" if rl["pred_overall"] else "FN"))
        if rl["pred_visual"] != rl["gt_visual_dup"] and rf["suite"] in ("controlled_conflict", "real_fivr"):
            err_types.append("visual_" + ("FP" if rl["pred_visual"] else "FN"))
        if rl["loc"] and rl["loc"]["mean_iou"] < 0.50:
            err_types.append(f"low_iou({rl['loc']['mean_iou']:.2f})")
        if rf["pred_overall"] != rl["pred_overall"]:
            err_types.append("fast_vs_full_diff")

        if err_types:
            sev = "high" if any(t.endswith(("FP", "FN")) for t in err_types) else "medium"
            if rl["overall_score"] >= 60 and not rl["gt_overall_dup"] and rl["audio_score"] >= 60:
                diag = "Audio similarity elevated overall score on visually distinct pair"
                sugg = "Separate visual-only vs audio-only thresholds cleanly in UI/API"
            elif rl["gt_overall_dup"] and not rl["pred_overall"]:
                diag = f"Missed match under transform '{rl['transform']}' (visual={rl['visual_score']}%, audio={rl['audio_score']}%)"
                sugg = "Check hflip/PiP/9:16 crop/4s-in-long sensitivity or 0.5fps temporal sampling"
            elif not rl["gt_overall_dup"] and rl["pred_overall"]:
                diag = f"False positive on {rl['category']} (visual={rl['visual_score']}%, audio={rl['audio_score']}%)"
                sugg = "Raise sim_floor or add temporal motion/scene-change verification on static/template scenes"
            else:
                diag = f"Localization mismatch (IoU={rl['loc'].get('mean_iou')}, pred_segs={len(rl['matched_segments'])}, gt_segs={len(rl['gt_segments'])})"
                sugg = "Increase adaptive FPS on short-overlap or multi-segment Smith-Waterman extraction"

            errors.append({
                "case_id": cid,
                "suite": rl["suite"],
                "category": rl["category"],
                "transform": rl["transform"],
                "gt_overall": rl["gt_overall_dup"],
                "gt_visual": rl["gt_visual_dup"],
                "gt_audio": rl["gt_audio_dup"],
                "fast_pred": rf["pred_overall"],
                "full_pred": rl["pred_overall"],
                "fast_overall": rf["overall_score"],
                "full_overall": rl["overall_score"],
                "visual_score": rl["visual_score"],
                "audio_score": rl["audio_score"],
                "text_score": rl["text_score"],
                "gt_segments": json.dumps(rl["gt_segments"]),
                "pred_segments_full": json.dumps(rl["matched_segments"]),
                "error_types": ";".join(err_types),
                "severity": sev,
                "diagnosis": diag,
                "suggestion": sugg,
            })

    # Write CSVs
    with (out_dir / f"{prefix}eval_cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        cols = ["case_id", "dataset", "suite", "category", "transform", "gt_overall_dup", "gt_visual_dup", "gt_audio_dup",
                "fast_overall", "fast_vis", "fast_aud", "fast_pred", "full_overall", "full_vis", "full_aud", "full_txt", "full_pred", "full_iou"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rf in rows_fast:
            rl = full_map[rf["case_id"]]
            w.writerow({
                "case_id": rf["case_id"], "dataset": rf["dataset"], "suite": rf["suite"],
                "category": rf["category"], "transform": rf["transform"],
                "gt_overall_dup": rf["gt_overall_dup"], "gt_visual_dup": rf["gt_visual_dup"], "gt_audio_dup": rf["gt_audio_dup"],
                "fast_overall": rf["overall_score"], "fast_vis": rf["visual_score"], "fast_aud": rf["audio_score"], "fast_pred": rf["pred_overall"],
                "full_overall": rl["overall_score"], "full_vis": rl["visual_score"], "full_aud": rl["audio_score"], "full_txt": rl["text_score"],
                "full_pred": rl["pred_overall"], "full_iou": rl["loc"].get("mean_iou", ""),
            })

    with (out_dir / f"{prefix}error_cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        if errors:
            w = csv.DictWriter(f, fieldnames=list(errors[0].keys()))
            w.writeheader()
            w.writerows(errors)

    # Legacy subset comparison if present
    legacy_summary = {}
    leg_path = EVAL_DIR / "predictions_legacy_subset.json"
    if leg_path.exists():
        leg = json.loads(leg_path.read_text(encoding="utf-8"))
        lmap = {x["case_id"]: x for x in leg.get("predictions", []) if "error" not in x}
        sub_gt = [r for r in rows_full if r["case_id"] in lmap]
        if sub_gt:
            leg_m = _binary_metrics(
                [r["gt_overall_dup"] for r in sub_gt],
                [lmap[r["case_id"]]["overall_score"] >= 55.0 for r in sub_gt],
                [lmap[r["case_id"]]["overall_score"] / 100.0 for r in sub_gt],
            )
            v2_sub_m = _binary_metrics(
                [r["gt_overall_dup"] for r in sub_gt],
                [r["pred_overall"] for r in sub_gt],
                [r["overall_score"] / 100.0 for r in sub_gt],
            )
            legacy_summary = {
                "n_pairs": len(sub_gt),
                "legacy_total_sec": leg.get("total_sec"),
                "legacy_metrics": leg_m,
                "v2_full_subset_metrics": v2_sub_m,
            }

    perf_summary = {}
    if perf_fast:
        perf_summary["fast"] = {
            "cold_total_sec": perf_fast["cold_total_sec"],
            "extract": _perf_stats(perf_fast["extract_times_sec"]),
            "compare": _perf_stats(perf_fast["compare_times_sec"]),
            "warm_e2e": _perf_stats(perf_fast["warm_e2e_times_sec"]),
            "warm_compare": _perf_stats(perf_fast["warm_compare_times_sec"]),
            "cache_size_mb": perf_fast["cache_size_mb"],
            "resources": perf_fast["resources"],
        }
    if perf_full:
        perf_summary["full"] = {
            "cold_total_sec": perf_full["cold_total_sec"],
            "extract": _perf_stats(perf_full["extract_times_sec"]),
            "compare": _perf_stats(perf_full["compare_times_sec"]),
            "warm_e2e": _perf_stats(perf_full["warm_e2e_times_sec"]),
            "warm_compare": _perf_stats(perf_full["warm_compare_times_sec"]),
            "cache_size_mb": perf_full["cache_size_mb"],
            "resources": perf_full["resources"],
        }
    if perf_smart:
        perf_summary["smart"] = {
            "cold_total_sec": perf_smart["cold_total_sec"],
            "extract": _perf_stats(perf_smart["extract_times_sec"]),
            "compare": _perf_stats(perf_smart["compare_times_sec"]),
            "warm_e2e": _perf_stats(perf_smart["warm_e2e_times_sec"]),
            "warm_compare": _perf_stats(perf_smart["warm_compare_times_sec"]),
            "cache_size_mb": perf_smart["cache_size_mb"],
            "resources": perf_smart["resources"],
        }

    eval_summary = {
        "meta": run_meta,
        "fast": sum_fast,
        "full": sum_full,
        "smart": sum_smart,
        "performance": perf_summary,
        "legacy_comparison": legacy_summary,
        "error_count": len(errors),
    }
    (out_dir / f"{prefix}eval_summary.json").write_text(json.dumps(eval_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.no_charts:
        o_fast, o_full = sum_fast["overall"], sum_full["overall"]
        print(f"Evaluation complete ({prefix or 'default'})! Total pairs={len(rows_full)}, Errors/LowIoU={len(errors)}")
        print(f"Fast Overall: Acc={o_fast['accuracy']} F1={o_fast['f1']} FPR={o_fast['fpr']} AUC={o_fast['roc_auc']}")
        if sum_smart:
            o_sm = sum_smart["overall"]
            print(f"Smart Overall: Acc={o_sm['accuracy']} F1={o_sm['f1']} FPR={o_sm['fpr']} AUC={o_sm['roc_auc']}")
        print(f"Full Overall: Acc={o_full['accuracy']} F1={o_full['f1']} FPR={o_full['fpr']} AUC={o_full['roc_auc']}")
        return

    # =========================================================================
    # Generate 4 Charts
    # =========================================================================
    # Chart 1: Suite F1/FPR + ROC Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    suites = sorted(sum_fast["by_suite"].keys())
    x = np.arange(len(suites))
    f1_f = [sum_fast["by_suite"][s]["overall"]["f1"] for s in suites]
    f1_l = [sum_full["by_suite"][s]["overall"]["f1"] for s in suites]
    acc_f = [sum_fast["by_suite"][s]["overall"]["accuracy"] for s in suites]
    acc_l = [sum_full["by_suite"][s]["overall"]["accuracy"] for s in suites]
    ax1.bar(x - 0.18, acc_f, 0.35, label="Fast Accuracy", color="#5b8def")
    ax1.bar(x + 0.18, acc_l, 0.35, label="Full Accuracy", color="#22c55e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(suites, rotation=22, ha="right", fontsize=9)
    ax1.set_ylim(0, 1.08)
    ax1.set_title("各測試集整體 Accuracy（Fast vs Full）")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    for label, rws, col in [("Fast", rows_fast, "#5b8def"), ("Full", rows_full, "#22c55e")]:
        yt = [r["gt_overall_dup"] for r in rws]
        ys = [r["overall_score"] / 100.0 for r in rws]
        fpr_c, tpr_c, _ = roc_curve(yt, ys)
        auc_v = roc_auc_score(yt, ys)
        ax2.plot(fpr_c, tpr_c, label=f"{label} (AUC={auc_v:.3f})", lw=2, color=col)
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax2.set_title("整體 ROC 曲線")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "01_suite_metrics_and_roc.png", dpi=150)
    plt.close()

    # Chart 2: Controlled Basic Transforms Recall & Partial Duration IoU
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    basic_cats = sorted({r["category"] for r in rows_full if r["suite"] == "controlled_basic"})
    rec_cats = [sum(1 for r in rows_full if r["category"] == c and r["pred_overall"]) / max(1, sum(1 for r in rows_full if r["category"] == c)) for c in basic_cats]
    y_pos = np.arange(len(basic_cats))
    ax1.barh(y_pos, rec_cats, color=["#22c55e" if v >= 0.99 else "#f59e0b" if v >= 0.5 else "#ef4444" for v in rec_cats])
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(basic_cats, fontsize=8.5)
    ax1.set_xlim(0, 1.08)
    ax1.set_title("基礎變形 Recall（Full 模式，各 3 樣本）")
    ax1.grid(axis="x", alpha=0.3)

    d_keys = ["3-5s", "6-15s", "16-30s", ">30s"]
    d_present = [k for k in d_keys if k in sum_full["localization"]["by_duration"]]
    d_rec = [sum_full["localization"]["by_duration"][k]["recall"] for k in d_present]
    d_iou = [sum_full["localization"]["by_duration"][k]["mean_iou"] for k in d_present]
    xd = np.arange(len(d_present))
    ax2.bar(xd - 0.18, d_rec, 0.35, label="偵測 Recall", color="#5b8def")
    ax2.bar(xd + 0.18, d_iou, 0.35, label="平均 Temporal IoU", color="#f59e0b")
    ax2.set_xticks(xd)
    ax2.set_xticklabels(d_present)
    ax2.set_ylim(0, 1.08)
    ax2.set_title("不同重合長度下的偵測率與定位 IoU")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "02_controlled_transforms_and_durations.png", dpi=150)
    plt.close()

    # Chart 3: Score Distributions across Positives, FIVR CS/IS, Hard Negatives
    fig, ax = plt.subplots(figsize=(11, 5))
    groups = [
        ("VCSL Pos", [r["overall_score"] for r in rows_full if r["category"] == "vcsl_positive"]),
        ("VCSL Neg", [r["overall_score"] for r in rows_full if r["category"] == "vcsl_negative"]),
        ("FIVR ND", [r["overall_score"] for r in rows_full if r["category"] == "fivr_ND"]),
        ("FIVR DS", [r["overall_score"] for r in rows_full if r["category"] == "fivr_DS"]),
        ("FIVR CS (難負)", [r["overall_score"] for r in rows_full if r["category"] == "fivr_CS"]),
        ("FIVR IS (難負)", [r["overall_score"] for r in rows_full if r["category"] == "fivr_IS"]),
        ("Blender 基本變形", [r["overall_score"] for r in rows_full if r["suite"] == "controlled_basic"]),
        ("Blender 部分重合", [r["overall_score"] for r in rows_full if r["suite"] == "controlled_partial"]),
        ("人工困難負樣本", [r["overall_score"] for r in rows_full if r["suite"] in ("hard_negatives", "hard_negatives_real")]),
    ]
    non_empty = [(n, v) for n, v in groups if v]
    ax.boxplot([v for _, v in non_empty], labels=[n for n, _ in non_empty], showfliers=True)
    ax.axhline(60.0, color="#ef4444", ls="--", lw=1.5, label="正式判定閾值 (60%)")
    ax.set_xticklabels([n for n, _ in non_empty], rotation=22, ha="right", fontsize=9)
    ax.set_ylim(-2, 105)
    ax.set_ylabel("綜合相似度分數 (%)")
    ax.set_title("各類別綜合相似度分布（Full 模式）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "03_score_distributions_and_conflicts.png", dpi=150)
    plt.close()

    # Chart 4: Latency & Resources (Fast vs Full)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    labels_p = ["提取 P50", "提取 P95", "熱比對 P50", "熱端對端 P50"]
    fast_v = [perf_summary["fast"]["extract"]["p50"], perf_summary["fast"]["extract"]["p95"], perf_summary["fast"]["warm_compare"]["p50"], perf_summary["fast"]["warm_e2e"]["p50"]]
    full_v = [perf_summary["full"]["extract"]["p50"], perf_summary["full"]["extract"]["p95"], perf_summary["full"]["warm_compare"]["p50"], perf_summary["full"]["warm_e2e"]["p50"]]
    xp = np.arange(len(labels_p))
    ax1.bar(xp - 0.18, fast_v, 0.35, label="Fast", color="#5b8def")
    ax1.bar(xp + 0.18, full_v, 0.35, label="Full", color="#22c55e")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(labels_p)
    ax1.set_ylabel("秒 (s)")
    ax1.set_title("特徵提取與比對延遲（冷／熱快取）")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    res_l = ["RAM Peak (MB)", "VRAM Torch (MB)", "VRAM SMI (MB)"]
    rf_v = [perf_summary["fast"]["resources"]["ram_peak_mb"], perf_summary["fast"]["resources"]["vram_torch_peak_mb"], perf_summary["fast"]["resources"]["vram_smi_peak_mb"]]
    rl_v = [perf_summary["full"]["resources"]["ram_peak_mb"], perf_summary["full"]["resources"]["vram_torch_peak_mb"], perf_summary["full"]["resources"]["vram_smi_peak_mb"]]
    xr = np.arange(len(res_l))
    ax2.bar(xr - 0.18, rf_v, 0.35, label="Fast", color="#5b8def")
    ax2.bar(xr + 0.18, rl_v, 0.35, label="Full", color="#22c55e")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(res_l)
    ax2.set_ylabel("MB")
    ax2.set_title("記憶體與 GPU VRAM 峰值消耗")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "04_latency_resources_and_legacy.png", dpi=150)
    plt.close()

    # =========================================================================
    # Write REPORT.md (Traditional Chinese, all 7 required sections)
    # =========================================================================
    o_fast, o_full = sum_fast["overall"], sum_full["overall"]
    ci_f, ci_l = sum_fast["overall_95ci"], sum_full["overall_95ci"]
    loc_f, loc_l = sum_fast["localization"], sum_full["localization"]

    lines = [
        "# 影片相似度比對引擎 V2.2 獨立準確度驗收報告",
        "",
        f"- **測試 Git Commit**: `{run_meta['git_head']}` (`{run_meta['git_branch']}`)",
        f"- **Pipeline 版本**: `{run_meta['pipeline_version']}` · **硬體**: `{run_meta['gpu']}`",
        f"- **總有效測試配對數**: **{len(rows_full)} 組**（凍結權重與閾值：`DEFAULT_WEIGHTS={run_meta['default_weights']}`，無任何演算法調整）",
        "",
        "## 整體總覽（Overall / Visual-Only / Audio-Only）",
        "",
        "| 評估維度 / 模式 | Acc | Bal Acc | Prec | Recall | F1 | FPR | FNR | ROC-AUC | PR-AUC | 95% CI (Clustered F1) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Fast 綜合判定** | {o_fast['accuracy']:.4f} | {o_fast['balanced_accuracy']:.4f} | {o_fast['precision']:.4f} | {o_fast['recall']:.4f} | {o_fast['f1']:.4f} | {o_fast['fpr']:.4f} | {o_fast['fnr']:.4f} | {o_fast['roc_auc']} | {o_fast['pr_auc']} | {ci_f.get('f1_95ci')} |",
        f"| **Full 綜合判定** | {o_full['accuracy']:.4f} | {o_full['balanced_accuracy']:.4f} | {o_full['precision']:.4f} | {o_full['recall']:.4f} | {o_full['f1']:.4f} | {o_full['fpr']:.4f} | {o_full['fnr']:.4f} | {o_full['roc_auc']} | {o_full['pr_auc']} | {ci_l.get('f1_95ci')} |",
        f"| **Fast 純視覺 (`gt_visual_dup`)** | {sum_fast['visual_only']['accuracy']:.4f} | {sum_fast['visual_only']['balanced_accuracy']:.4f} | {sum_fast['visual_only']['precision']:.4f} | {sum_fast['visual_only']['recall']:.4f} | {sum_fast['visual_only']['f1']:.4f} | {sum_fast['visual_only']['fpr']:.4f} | {sum_fast['visual_only']['fnr']:.4f} | {sum_fast['visual_only']['roc_auc']} | {sum_fast['visual_only']['pr_auc']} | — |",
        f"| **Full 純視覺 (`gt_visual_dup`)** | {sum_full['visual_only']['accuracy']:.4f} | {sum_full['visual_only']['balanced_accuracy']:.4f} | {sum_full['visual_only']['precision']:.4f} | {sum_full['visual_only']['recall']:.4f} | {sum_full['visual_only']['f1']:.4f} | {sum_full['visual_only']['fpr']:.4f} | {sum_full['visual_only']['fnr']:.4f} | {sum_full['visual_only']['roc_auc']} | {sum_full['visual_only']['pr_auc']} | — |",
        f"| **Full 純音訊 (`gt_audio_dup`)** | {sum_full['audio_only']['accuracy']:.4f} | {sum_full['audio_only']['balanced_accuracy']:.4f} | {sum_full['audio_only']['precision']:.4f} | {sum_full['audio_only']['recall']:.4f} | {sum_full['audio_only']['f1']:.4f} | {sum_full['audio_only']['fpr']:.4f} | {sum_full['audio_only']['fnr']:.4f} | {sum_full['audio_only']['roc_auc']} | {sum_full['audio_only']['pr_auc']} | — |",
        "",
        "![各測試集 Accuracy 與 ROC](charts/01_suite_metrics_and_roc.png)",
        "",
        "## 1. 真實世界資料集結果（VCSL & FIVR-200K）",
        "",
        f"- **VCSL 綜合判定（Full）**: `{sum_full['by_suite'].get('real_vcsl', {}).get('overall')}`",
        f"- **VCSL 官方 `metric.py` 片段評估（Full）**: `{sum_full['vcsl_official']}`",
        f"- **FIVR-200K 綜合判定（Full）**: `{sum_full['by_suite'].get('real_fivr', {}).get('overall')}`",
        "",
        "## 2. 人工生成變形測試結果（Blender 7 部開放電影）",
        "",
        f"- **基礎變形（Full）**: `{sum_full['by_suite'].get('controlled_basic', {}).get('overall')}`",
        f"- **部分重合與時間定位（Full）**: `{sum_full['by_suite'].get('controlled_partial', {}).get('overall')}`",
        f"- **音訊/視覺衝突（Full — 綜合 / 純視覺）**: `{sum_full['by_suite'].get('controlled_conflict', {})}`",
        "",
        "![基礎變形 Recall 與不同重合長度定位](charts/02_controlled_transforms_and_durations.png)",
        "",
        "## 3. 困難負樣本結果",
        "",
        f"- **合成困難負樣本（Full）**: `{sum_full['by_suite'].get('hard_negatives', {})}`",
        f"- **真實 YouTube 困難負樣本（Full）**: `{sum_full['by_suite'].get('hard_negatives_real', {})}`",
        "",
        "![各類別分數分布](charts/03_score_distributions_and_conflicts.png)",
        "",
        "## 4. 各種重複片段長度的偵測表現與時間定位指標",
        "",
        f"- **整體定位指標（Full）**: Mean IoU=`{loc_l['mean_iou']}`, Median IoU=`{loc_l['median_iou']}`, IoU>=0.5=`{loc_l['iou_ge_05_rate']}`, Seg F1(@0.3)=`{loc_l['seg_f1_03']}`, Start MAE=`{loc_l['start_mae_sec']}s`, End MAE=`{loc_l['end_mae_sec']}s`, Multi-Seg Miss=`{loc_l['multi_seg_miss_rate']}`, Non-Overlap FP=`{loc_l['non_overlap_fp_rate']}`",
        f"- **依重合長度分組**: `{loc_l['by_duration']}`",
        "",
        "## 5. Fast 與 Full 模式的差異（準確度、延遲與資源消耗）",
        "",
        f"- **Fast 效能**: 冷提取 P50=`{perf_summary['fast']['extract']['p50']}s` / P95=`{perf_summary['fast']['extract']['p95']}s`, 熱比對 P50=`{perf_summary['fast']['warm_compare']['p50']}s`, RAM Peak=`{perf_summary['fast']['resources']['ram_peak_mb']}MB`, VRAM Torch Peak=`{perf_summary['fast']['resources']['vram_torch_peak_mb']}MB`, 快取=`{perf_summary['fast']['cache_size_mb']}MB`",
        f"- **Full 效能**: 冷提取 P50=`{perf_summary['full']['extract']['p50']}s` / P95=`{perf_summary['full']['extract']['p95']}s`, 熱比對 P50=`{perf_summary['full']['warm_compare']['p50']}s`, RAM Peak=`{perf_summary['full']['resources']['ram_peak_mb']}MB`, VRAM Torch Peak=`{perf_summary['full']['resources']['vram_torch_peak_mb']}MB`, 快取=`{perf_summary['full']['cache_size_mb']}MB`",
        "",
        "![延遲與資源消耗](charts/04_latency_resources_and_legacy.png)",
        "",
        "## 6. 舊版（`main`）與新版引擎對比（30 組分層抽樣）",
        "",
        f"- `{legacy_summary if legacy_summary else run_meta.get('legacy_subset')}`",
        "",
        "## 7. 目前系統最可靠與最不可靠的使用情境（誤判/漏判統計）",
        "",
        f"- 共記錄 **{len(errors)}** 筆異常/誤判/漏判/低 IoU 案例，完整明細見 [`error_cases.csv`](error_cases.csv)。",
        "",
        "### 一鍵重新執行指令",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe benchmarks\\independent_eval\\prepare_datasets.py",
        ".\\.venv\\Scripts\\python.exe benchmarks\\independent_eval\\generate_controlled.py",
        ".\\.venv\\Scripts\\python.exe benchmarks\\independent_eval\\build_manifest.py",
        ".\\.venv\\Scripts\\python.exe benchmarks\\independent_eval\\run_benchmark.py",
        ".\\.venv\\Scripts\\python.exe benchmarks\\independent_eval\\evaluate.py",
        "```",
    ]
    (EVAL_DIR / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Evaluation complete! Total pairs={len(rows_full)}, Errors/LowIoU={len(errors)}")
    print(f"Fast Overall: Acc={o_fast['accuracy']} F1={o_fast['f1']} FPR={o_fast['fpr']} AUC={o_fast['roc_auc']}")
    print(f"Full Overall: Acc={o_full['accuracy']} F1={o_full['f1']} FPR={o_full['fpr']} AUC={o_full['roc_auc']}")


if __name__ == "__main__":
    main()
