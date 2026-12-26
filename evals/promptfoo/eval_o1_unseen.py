#!/usr/bin/env python3
"""O-1: 未見 6 言語 (ko/es/id/hi/vi/pt) × 未見 12 シナリオ (計 72 件) の汎化性能評価スクリプト。

ベースライン (bedrock) vs 改善版 (bedrock_v2) を同一の未見データセットで実行し、
言語別の FN / FP / Recall / Precision / F1、6 言語シナリオ一致率、主条文一致率、
日本語訳カバー率、レイテンシを集計する。

Usage:
    AWS_PROFILE=lecture-practical-ai-engineering AWS_DEFAULT_REGION=us-east-1 \
      ../../.venv/bin/python eval_o1_unseen.py --out output/o1_unseen_eval.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LAMBDA_DIR = _REPO_ROOT / "lambda"
if str(_LAMBDA_DIR) not in sys.path:
    sys.path.insert(0, str(_LAMBDA_DIR))

from app_inspect.services.violation_detector import ViolationDetector  # noqa: E402


def score_o1_results(
    cases: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    tp = fp = fn = tn = errors = 0
    art_strict_ok = art_accept_ok = art_total = 0
    trans_ok = 0
    compound_count = 0
    latencies: list[float] = []

    per_lang: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "art_ok": 0, "art_acc": 0, "art_tot": 0, "trans_ok": 0}
    )
    scenario_verdicts: dict[str, dict[str, bool]] = defaultdict(dict)
    mistakes: list[dict[str, Any]] = []

    for case, pred in zip(cases, predictions):
        lang = case["language"]
        sid = case["scenario_id"]
        exp_v = bool(case["expected_is_violation"])
        pred_v = bool(pred.get("is_violation"))
        if pred.get("is_error"):
            errors += 1
        if pred.get("latency_sec") is not None:
            latencies.append(float(pred["latency_sec"]))

        pl = per_lang[lang]
        pl["n"] += 1
        scenario_verdicts[sid][lang] = pred_v

        if pred.get("translation_ja"):
            trans_ok += 1
            pl["trans_ok"] += 1
        if len(pred.get("violating_articles") or []) >= 2:
            compound_count += 1

        if exp_v and pred_v:
            tp += 1
            pl["tp"] += 1
            exp_art = case.get("expected_article")
            acc_arts = set(case.get("acceptable_articles") or ([exp_art] if exp_art else []))
            if exp_art:
                art_total += 1
                pl["art_tot"] += 1
                if pred.get("article_id") == exp_art:
                    art_strict_ok += 1
                    pl["art_ok"] += 1
                if pred.get("article_id") in acc_arts:
                    art_accept_ok += 1
                    pl["art_acc"] += 1
        elif exp_v and not pred_v:
            fn += 1
            pl["fn"] += 1
            mistakes.append({
                "id": case["id"],
                "type": "FN",
                "language": lang,
                "category": case["category"],
                "expected_article": case.get("expected_article"),
                "pred_article": pred.get("article_id"),
                "warning_score": pred.get("warning_score"),
                "reason": pred.get("reason"),
            })
        elif not exp_v and pred_v:
            fp += 1
            pl["fp"] += 1
            mistakes.append({
                "id": case["id"],
                "type": "FP",
                "language": lang,
                "category": case["category"],
                "expected_article": None,
                "pred_article": pred.get("article_id"),
                "warning_score": pred.get("warning_score"),
                "reason": pred.get("reason"),
            })
        else:
            tn += 1
            pl["tn"] += 1

    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0

    # Per-language metrics + Recall gap
    per_lang_summary: dict[str, dict[str, Any]] = {}
    lang_recalls: list[float] = []
    for lang, c in sorted(per_lang.items()):
        l_rec = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        l_prec = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        l_f1 = 2 * l_rec * l_prec / (l_rec + l_prec) if (l_rec + l_prec) else 0.0
        lang_recalls.append(l_rec)
        per_lang_summary[lang] = {
            **c,
            "recall": l_rec,
            "precision": l_prec,
            "f1": l_f1,
        }

    # 6-language scenario consistency
    six_total = sum(1 for vmap in scenario_verdicts.values() if len(vmap) == 6)
    six_same = sum(1 for vmap in scenario_verdicts.values() if len(vmap) == 6 and len(set(vmap.values())) == 1)
    split_scenarios = sorted(
        sid for sid, vmap in scenario_verdicts.items() if len(vmap) == 6 and len(set(vmap.values())) > 1
    )

    lat_sorted = sorted(latencies)
    p95 = lat_sorted[int(len(lat_sorted) * 0.95)] if lat_sorted else 0.0

    return {
        "total": len(cases),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "errors": errors,
        "recall": rec,
        "precision": prec,
        "f1": f1,
        "min_lang_recall": min(lang_recalls) if lang_recalls else 0.0,
        "max_lang_recall_gap": (max(lang_recalls) - min(lang_recalls)) if lang_recalls else 0.0,
        "six_lang_total": six_total,
        "six_lang_same": six_same,
        "six_lang_consistency": six_same / six_total if six_total else 0.0,
        "split_scenarios": split_scenarios,
        "art_strict_ok": art_strict_ok,
        "art_accept_ok": art_accept_ok,
        "art_total": art_total,
        "trans_ok": trans_ok,
        "compound_count": compound_count,
        "latency_median": statistics.median(latencies) if latencies else 0.0,
        "latency_p95": p95,
        "per_lang": per_lang_summary,
        "mistakes": mistakes,
    }


def _eval_one(case: dict[str, Any], mode: str, model_id: str) -> dict[str, Any]:
    detector = ViolationDetector(
        openai_client=None,
        judge_model=model_id,
        detection_mode=mode,
    )
    t0 = time.monotonic()
    res = detector.detect(case["text"])
    elapsed = round(time.monotonic() - t0, 3)
    return {
        "id": case["id"],
        "is_violation": res.is_violation,
        "article_id": res.article_id,
        "warning_score": res.warning_score,
        "detected_language": res.detected_language,
        "translation_ja": res.translation_ja,
        "violating_articles": res.violating_articles or [],
        "reason": res.reason,
        "method": res.method,
        "is_error": res.is_error,
        "latency_sec": elapsed,
    }


def run_mode(
    cases: list[dict[str, Any]],
    *,
    mode: str,
    model_id: str,
    concurrency: int = 6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    preds_by_id: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        fut_map = {ex.submit(_eval_one, c, mode, model_id): c["id"] for c in cases}
        for fut in concurrent.futures.as_completed(fut_map):
            pred = fut.result()
            preds_by_id[pred["id"]] = pred
    preds = [preds_by_id[c["id"]] for c in cases]
    metrics = score_o1_results(cases, preds)
    return preds, metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Run O-1 unseen 6-language generalization benchmark.")
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets_public" / "o1_unseen_eval.json",
    )
    ap.add_argument("--model", default="us.amazon.nova-lite-v1:0")
    ap.add_argument("--modes", default="bedrock,bedrock_v2")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cases = json.loads(args.dataset.read_text(encoding="utf-8"))["cases"]
    results: dict[str, Any] = {}
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        preds, m = run_mode(cases, mode=mode, model_id=args.model, concurrency=args.concurrency)
        results[mode] = {"metrics": m, "predictions": preds}
        print(
            f"[{mode}] FN={m['fn']} FP={m['fp']} Rec={m['recall']:.3f} Prec={m['precision']:.3f} F1={m['f1']:.3f} | "
            f"MinLangRec={m['min_lang_recall']:.3f} Gap={m['max_lang_recall_gap']:.3f} | "
            f"6LangSame={m['six_lang_same']}/{m['six_lang_total']} ({m['six_lang_consistency']:.1%}) | "
            f"ArtAccept={m['art_accept_ok']}/{m['art_total']} ArtStrict={m['art_strict_ok']}/{m['art_total']} | "
            f"TransJA={m['trans_ok']}/{m['total']} LatMed={m['latency_median']:.2f}s Err={m['errors']}"
        )
        for lang, pl in m["per_lang"].items():
            print(
                f"  {lang}: FN={pl['fn']} FP={pl['fp']} Rec={pl['recall']:.3f} Prec={pl['precision']:.3f} "
                f"F1={pl['f1']:.3f} ArtAcc={pl['art_acc']}/{pl['art_tot']} TransJA={pl['trans_ok']}/{pl['n']}"
            )
        if m["mistakes"]:
            print("  MISTAKES:", [(x["id"], x["type"], x["pred_article"], x["reason"]) for x in m["mistakes"]])

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved detailed results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
