#!/usr/bin/env python3
"""継続的改善ループ (Feedback Loop) ツール — 課題 1 対応。

管理者の Slack ボタン操作（「警告を送る」= 承認 / 「対応不要」= 却下）で Notion 違反ログ DB に
蓄積された確定フィードバックをもとに、以下を実行する:
1. PII マスク済みの回帰評価テストケース (promptfoo YAML) の自動生成
2. 警告度 (warning_score / confidence) のしきい値キャリブレーションレポート生成
   （目標再現率を維持しつつ誤検知を最小化する最適 WARN_THRESHOLD を自動試算）

使い方:
    # Notion エクスポート JSON からしきい値キャリブレーション＋匿名化テスト生成
    python feedback_loop.py --input feedback_export.json --calibrate --min-recall 0.98 \\
        --export-yaml datasets/feedback_regression.yaml
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

# 確定ステータスと正解ラベルの対応（docs/research/20261013_detection_model_migration.md 準拠）
WARN_STATUSES = {"警告済み", "対応終了", "期限超過", "再警告済み"}
SAFE_STATUSES = {"対応不要"}

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_SLACK_MENTION_RE = re.compile(r"<@[A-Z0-9]+(?:\|[^>]+)?>")
_HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.-]{2,32}")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-().]{7,}\d)")
_URL_PATH_RE = re.compile(r"(https?://[^/\s]+)(/[^\s]*)")


def anonymize_text(text: str) -> str:
    """実在ユーザーの個人情報を除去・マスクする (M-7 準拠)."""
    s = text or ""
    s = _EMAIL_RE.sub("<EMAIL>", s)
    s = _SLACK_MENTION_RE.sub("<USER>", s)
    s = _HANDLE_RE.sub("<USER>", s)
    s = _PHONE_RE.sub("<PHONE>", s)
    s = _URL_PATH_RE.sub(lambda m: f"{m.group(1)}/<REDACTED>", s)
    return s.strip()


def _extract_notion_text(prop: dict[str, Any] | None) -> str:
    if not isinstance(prop, dict):
        return ""
    for key in ("title", "rich_text"):
        items = prop.get(key)
        if isinstance(items, list) and items:
            return "".join(
                (x.get("plain_text") or (x.get("text") or {}).get("content") or "")
                for x in items
                if isinstance(x, dict)
            ).strip()
    return ""


def parse_feedback_record(raw: dict[str, Any], index: int = 1) -> dict[str, Any] | None:
    """Notion ページ形式または簡易 JSON レコードを正規化する。未確定レコードは None。"""
    if "properties" in raw and isinstance(raw["properties"], dict):
        props = raw["properties"]
        status = ((props.get("対応ステータス") or {}).get("select") or {}).get("name") or ""
        text = _extract_notion_text(props.get("投稿内容"))
        article_id = _extract_notion_text(props.get("条文ID")) or ""
        conf_raw = (props.get("信頼度") or {}).get("number")
        score = int(round(float(conf_raw) * 100)) if isinstance(conf_raw, (int, float)) else None
        lang = _extract_notion_text(props.get("言語")) or "unknown"
        rec_id = str(raw.get("id") or f"FB-{index:04d}")
    else:
        status = str(raw.get("status") or raw.get("対応ステータス") or "").strip()
        text = str(raw.get("text") or raw.get("post_content") or "").strip()
        article_id = str(raw.get("article_id") or raw.get("expected_article") or "").strip()
        if raw.get("warning_score") is not None:
            score = int(round(float(raw["warning_score"])))
        elif raw.get("confidence") is not None:
            c = float(raw["confidence"])
            score = int(round(c * 100)) if c <= 1.0 else int(round(c))
        else:
            score = None
        lang = str(raw.get("language") or "unknown").strip().lower()
        rec_id = str(raw.get("id") or f"FB-{index:04d}")

    if status in WARN_STATUSES:
        expected_is_violation = True
    elif status in SAFE_STATUSES:
        expected_is_violation = False
    else:
        return None

    if not text:
        return None

    return {
        "id": f"FB-{rec_id[-8:]}",
        "status": status,
        "text": anonymize_text(text),
        "expected_is_violation": expected_is_violation,
        "expected_article": article_id if expected_is_violation else "",
        "warning_score": max(0, min(100, score)) if score is not None else None,
        "language": lang,
    }


def load_feedback_records(path: Path) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if path.suffix == ".jsonl":
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict) and isinstance(parsed.get("results"), list):
            items = parsed["results"]
        elif isinstance(parsed, list):
            items = parsed
        else:
            raise ValueError("Unsupported feedback JSON format")

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        rec = parse_feedback_record(item, index=idx)
        if rec is not None:
            records.append(rec)
    return records


def calibrate_threshold(
    records: list[dict[str, Any]],
    *,
    min_recall: float = 0.98,
    thresholds: list[int] | None = None,
) -> dict[str, Any]:
    scored = [r for r in records if r.get("warning_score") is not None]
    ths = thresholds or list(range(20, 85, 5))
    table: list[dict[str, Any]] = []

    for th in ths:
        tp = sum(1 for r in scored if r["expected_is_violation"] and r["warning_score"] >= th)
        fn = sum(1 for r in scored if r["expected_is_violation"] and r["warning_score"] < th)
        fp = sum(1 for r in scored if not r["expected_is_violation"] and r["warning_score"] >= th)
        tn = sum(1 for r in scored if not r["expected_is_violation"] and r["warning_score"] < th)
        recall = tp / (tp + fn) if (tp + fn) else 1.0
        precision = tp / (tp + fp) if (tp + fp) else 1.0
        f1 = (2 * recall * precision / (recall + precision)) if (recall + precision) else 0.0
        table.append({
            "threshold": th,
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
            "alerts": tp + fp,
        })

    # 目標再現率を満たす中で適合率(F1)が最大、同率ならしきい値が高いものを推奨
    eligible = [row for row in table if row["recall"] >= min_recall]
    if eligible:
        recommended = max(eligible, key=lambda r: (r["precision"], r["f1"], r["threshold"]))
    else:
        recommended = max(table, key=lambda r: (r["recall"], r["f1"])) if table else None

    return {
        "n_scored": len(scored),
        "n_positive": sum(1 for r in scored if r["expected_is_violation"]),
        "n_negative": sum(1 for r in scored if not r["expected_is_violation"]),
        "min_recall": min_recall,
        "recommended_threshold": recommended["threshold"] if recommended else None,
        "recommended_metrics": recommended,
        "table": table,
    }


def export_promptfoo_yaml(records: list[dict[str, Any]], output_path: Path) -> int:
    cases = []
    for r in records:
        cases.append({
            "description": f"{r['id']} [{'違反' if r['expected_is_violation'] else '非違反'}] feedback({r['status']})",
            "vars": {
                "id": r["id"],
                "scenario_id": r["id"],
                "language": r["language"],
                "text": r["text"],
                "expected_is_violation": r["expected_is_violation"],
                "expected_article": r["expected_article"],
                "category": "admin_feedback",
                "length": "feedback",
                "intent": "feedback",
                "degree": "feedback",
                "noise": "anonymized",
            },
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(cases, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return len(cases)


def main() -> int:
    ap = argparse.ArgumentParser(description="Admin feedback loop: anonymize, export eval cases, and calibrate WARN_THRESHOLD.")
    ap.add_argument("--input", type=Path, required=True, help="Notion export JSON/JSONL file")
    ap.add_argument("--calibrate", action="store_true", help="Print threshold calibration table")
    ap.add_argument("--min-recall", type=float, default=0.98, help="Minimum recall target for recommended threshold")
    ap.add_argument("--export-yaml", type=Path, help="Write anonymized promptfoo testcases YAML")
    args = ap.parse_args()

    records = load_feedback_records(args.input)
    status_counts = Counter(r["status"] for r in records)
    print(f"Loaded {len(records)} confirmed feedback records: {dict(status_counts)}")

    if args.calibrate:
        report = calibrate_threshold(records, min_recall=args.min_recall)
        print(f"\nThreshold Calibration (n={report['n_scored']}, pos={report['n_positive']}, neg={report['n_negative']}, min_recall={args.min_recall:.2f})")
        print("| WARN_THRESHOLD | FN | FP | Recall | Precision | F1 | Alerts |")
        print("|---:|---:|---:|---:|---:|---:|---:|")
        for row in report["table"]:
            print(f"| {row['threshold']}% | {row['fn']} | {row['fp']} | {row['recall']:.3f} | {row['precision']:.3f} | {row['f1']:.3f} | {row['alerts']} |")
        rec = report["recommended_metrics"]
        if rec:
            print(f"\nRecommended WARN_THRESHOLD: {rec['threshold']}% (Recall={rec['recall']:.3f}, Precision={rec['precision']:.3f}, FN={rec['fn']}, FP={rec['fp']})")

    if args.export_yaml:
        n = export_promptfoo_yaml(records, args.export_yaml)
        print(f"Exported {n} anonymized test cases to {args.export_yaml}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
