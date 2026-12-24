#!/usr/bin/env python3
"""O-2: 複合違反データセット (datasets_public/compound_articles.json) を用いた
ベースライン vs 改善版 (bedrock_v2) の多ラベル条文評価・根拠充実度評価スクリプト。

Usage:
    AWS_PROFILE=lecture-practical-ai-engineering AWS_DEFAULT_REGION=us-east-1 \
      ../../.venv/bin/python eval_compound_articles.py --out output/o2_compound_eval.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LAMBDA_DIR = _REPO_ROOT / "lambda"
if str(_LAMBDA_DIR) not in sys.path:
    sys.path.insert(0, str(_LAMBDA_DIR))

from app_inspect.services.violation_detector import ViolationDetector  # noqa: E402

_UNICODE_ESCAPE_RE = re.compile(r"\\u[0-9a-fA-F]{4}")


def score_compound_predictions(
    cases: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """複合違反ケースに対する多ラベル条文評価指標を計算する。

    - violation_recall: 違反として検知できた割合
    - primary_match: 主条文 (1番目) が expected_primary_candidates に含まれる割合
    - micro_recall / micro_precision / micro_f1: expected_articles に対する多ラベル評価
      (optional_articles に含まれる妥当な併記条文は FP として減点しない調整精度も併記)
    - full_compound_coverage: expected_articles の全条文を漏れなく抽出できた投稿の割合
    - evidence_complete_rate / rationale_complete_rate: 全出力条文に根拠・理由が付与された割合
    """
    n = len(cases)
    detected = 0
    primary_ok = 0
    full_coverage = 0
    evidence_ok = 0
    rationale_ok = 0
    unicode_escape_issues = 0
    local_rule_total = 0
    local_rule_primary_ok = 0

    micro_tp = 0
    micro_fn = 0
    micro_fp_strict = 0
    micro_fp_adj = 0

    details: list[dict[str, Any]] = []
    for case, pred in zip(cases, predictions):
        is_viol = bool(pred.get("is_violation"))
        if is_viol:
            detected += 1

        exp_primaries = set(case.get("expected_primary_candidates") or [])
        exp_req = set(case.get("expected_articles") or [])
        exp_opt = set(case.get("optional_articles") or [])

        pred_primary = pred.get("article_id")
        va = [a for a in (pred.get("violating_articles") or []) if isinstance(a, dict)]
        if va:
            pred_set = {str(a.get("article_id")) for a in va if a.get("article_id")}
            if not pred_primary and va[0].get("article_id"):
                pred_primary = va[0].get("article_id")
        else:
            pred_set = {pred_primary} if (is_viol and pred_primary) else set()

        is_primary_ok = is_viol and (pred_primary in exp_primaries)
        if is_primary_ok:
            primary_ok += 1

        if case.get("extra_articles"):
            local_rule_total += 1
            if is_primary_ok:
                local_rule_primary_ok += 1

        tp_set = exp_req & pred_set
        fn_set = exp_req - pred_set
        fp_strict_set = pred_set - exp_req
        fp_adj_set = pred_set - (exp_req | exp_opt)

        micro_tp += len(tp_set)
        micro_fn += len(fn_set)
        micro_fp_strict += len(fp_strict_set)
        micro_fp_adj += len(fp_adj_set)

        is_full_cov = is_viol and len(fn_set) == 0
        if is_full_cov:
            full_coverage += 1

        ev_ok = bool(va) and all(str(a.get("evidence") or "").strip() for a in va)
        rat_ok = bool(va) and all(str(a.get("rationale") or "").strip() for a in va)
        if ev_ok:
            evidence_ok += 1
        if rat_ok:
            rationale_ok += 1
        if va and _UNICODE_ESCAPE_RE.search(
            " ".join(f"{a.get('evidence', '')} {a.get('rationale', '')}" for a in va)
        ):
            unicode_escape_issues += 1

        details.append({
            "id": case["id"],
            "language": case["language"],
            "is_violation": is_viol,
            "expected_primary": sorted(exp_primaries),
            "pred_primary": pred_primary,
            "primary_ok": is_primary_ok,
            "expected_articles": sorted(exp_req),
            "pred_articles": sorted(pred_set),
            "missed_articles": sorted(fn_set),
            "extra_unexpected": sorted(fp_adj_set),
            "full_coverage": is_full_cov,
            "evidence_ok": ev_ok,
            "rationale_ok": rat_ok,
        })

    m_rec = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) else 0.0
    m_prec_strict = micro_tp / (micro_tp + micro_fp_strict) if (micro_tp + micro_fp_strict) else 0.0
    m_prec_adj = micro_tp / (micro_tp + micro_fp_adj) if (micro_tp + micro_fp_adj) else 0.0
    m_f1_strict = 2 * m_rec * m_prec_strict / (m_rec + m_prec_strict) if (m_rec + m_prec_strict) else 0.0
    m_f1_adj = 2 * m_rec * m_prec_adj / (m_rec + m_prec_adj) if (m_rec + m_prec_adj) else 0.0

    return {
        "total_cases": n,
        "detected": detected,
        "violation_recall": detected / n if n else 0.0,
        "primary_ok": primary_ok,
        "primary_accuracy": primary_ok / n if n else 0.0,
        "full_compound_coverage": full_coverage,
        "full_compound_coverage_rate": full_coverage / n if n else 0.0,
        "micro_tp": micro_tp,
        "micro_fn": micro_fn,
        "micro_fp_strict": micro_fp_strict,
        "micro_fp_adj": micro_fp_adj,
        "micro_recall": m_rec,
        "micro_precision_strict": m_prec_strict,
        "micro_precision_adj": m_prec_adj,
        "micro_f1_strict": m_f1_strict,
        "micro_f1_adj": m_f1_adj,
        "evidence_ok": evidence_ok,
        "evidence_rate": evidence_ok / n if n else 0.0,
        "rationale_ok": rationale_ok,
        "rationale_rate": rationale_ok / n if n else 0.0,
        "unicode_escape_issues": unicode_escape_issues,
        "local_rule_total": local_rule_total,
        "local_rule_primary_ok": local_rule_primary_ok,
        "details": details,
    }


def run_mode(
    cases: list[dict[str, Any]],
    *,
    mode: str,
    model_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    detector = ViolationDetector(
        openai_client=None,
        judge_model=model_id,
        detection_mode=mode,
    )
    preds: list[dict[str, Any]] = []
    for case in cases:
        t0 = time.monotonic()
        res = detector.detect(case["text"], extra_articles=case.get("extra_articles"))
        elapsed = round(time.monotonic() - t0, 3)
        preds.append({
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
        })
    metrics = score_compound_predictions(cases, preds)
    return preds, metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate compound article detection (O-2).")
    ap.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets_public" / "compound_articles.json",
    )
    ap.add_argument("--model", default="us.amazon.nova-lite-v1:0")
    ap.add_argument("--modes", default="bedrock,bedrock_v2")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cases = json.loads(args.dataset.read_text(encoding="utf-8"))["cases"]
    results: dict[str, Any] = {}
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        preds, metrics = run_mode(cases, mode=mode, model_id=args.model)
        results[mode] = {"metrics": metrics, "predictions": preds}
        print(
            f"[{mode}] ViolRec={metrics['detected']}/{metrics['total_cases']} ({metrics['violation_recall']:.1%}) | "
            f"Primary={metrics['primary_ok']}/{metrics['total_cases']} ({metrics['primary_accuracy']:.1%}) | "
            f"FullCompound={metrics['full_compound_coverage']}/{metrics['total_cases']} ({metrics['full_compound_coverage_rate']:.1%}) | "
            f"MicroRec={metrics['micro_recall']:.3f} MicroPrec(adj)={metrics['micro_precision_adj']:.3f} MicroF1(adj)={metrics['micro_f1_adj']:.3f} | "
            f"Evidence={metrics['evidence_ok']}/{metrics['total_cases']} LocalRule={metrics['local_rule_primary_ok']}/{metrics['local_rule_total']}"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved detailed results to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
