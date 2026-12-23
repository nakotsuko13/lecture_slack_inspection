#!/usr/bin/env python3
"""warning_score の ROC-AUC・しきい値スイープ・Prompt Caching ヒット率・カスケード内訳を集計する。"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def compute_roc_auc(y_true: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("result_json", type=Path)
    ap.add_argument("--thresholds", default="20,30,40,45,50,55,60,70")
    args = ap.parse_args()

    items = json.loads(args.result_json.read_text(encoding="utf-8"))["results"]["results"]
    # 1 回目のみ抽出
    seen = set()
    rows = []
    for it in items:
        pid = it["vars"]["id"]
        if pid in seen:
            continue
        seen.add(pid)
        out = (it.get("response") or {}).get("output") or {}
        if out.get("error"):
            continue
        rows.append((it["vars"], out))

    y_true = [1 if bool(v["expected_is_violation"]) else 0 for v, _ in rows]
    scores = [float(o.get("warning_score")) for _, o in rows if o.get("warning_score") is not None]
    if len(scores) == len(rows):
        auc = compute_roc_auc(y_true, scores)
        pos_scores = [s for y, s in zip(y_true, scores) if y == 1]
        neg_scores = [s for y, s in zip(y_true, scores) if y == 0]
        print(f"=== Score Calibration ({args.result_json.name}, n={len(rows)}) ===")
        print(f"ROC-AUC: {auc:.4f}")
        print(f"Violation scores: min={min(pos_scores):.0f}, median={sorted(pos_scores)[len(pos_scores)//2]:.0f}, max={max(pos_scores):.0f}")
        print(f"Safe scores     : min={min(neg_scores):.0f}, median={sorted(neg_scores)[len(neg_scores)//2]:.0f}, max={max(neg_scores):.0f}")
        print("\n| threshold | FN | FP | Recall | Precision | F1 | Alerts |")
        print("|---:|---:|---:|---:|---:|---:|---:|")
        for th in [int(x) for x in args.thresholds.split(",") if x.strip()]:
            tp = sum(1 for y, s in zip(y_true, scores) if y == 1 and s >= th)
            fn = sum(1 for y, s in zip(y_true, scores) if y == 1 and s < th)
            fp = sum(1 for y, s in zip(y_true, scores) if y == 0 and s >= th)
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
            print(f"| {th}% | {fn} | {fp} | {rec:.3f} | {prec:.3f} | {f1:.3f} | {tp+fp} |")

    # Prompt Caching & Cascade stats
    total_in = total_cached = total_cw = total_out = 0
    methods = Counter()
    trans_non_ja_ok = trans_non_ja_total = 0
    compound_count = 0
    for v, o in rows:
        methods[o.get("method") or "unknown"] += 1
        if v["language"] != "ja":
            trans_non_ja_total += 1
            if o.get("translation_ja"):
                trans_non_ja_ok += 1
        if len(o.get("violating_articles") or []) >= 2:
            compound_count += 1
        for c in o.get("calls") or []:
            total_in += int(c.get("in", 0) or 0)
            total_cached += int(c.get("cached", 0) or 0)
            total_cw += int(c.get("cache_write", 0) or 0)
            total_out += int(c.get("out", 0) or 0)

    denom = total_in + total_cached + total_cw
    hit_rate = (total_cached / denom) if denom else 0.0
    print(f"\nMethods: {dict(methods)}")
    print(f"Tokens: uncached_in={total_in:,}, cache_read={total_cached:,} ({hit_rate:.1%}), cache_write={total_cw:,}, out={total_out:,}")
    print(f"Non-ja translations populated: {trans_non_ja_ok}/{trans_non_ja_total}")
    print(f"Posts with >=2 compound articles: {compound_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
