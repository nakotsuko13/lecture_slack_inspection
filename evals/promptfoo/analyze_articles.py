#!/usr/bin/env python3
"""O-2: 条文の一致率・言語間条文一貫性・3回再現安定性・根拠充実度・複合条文分布を集計する。

Usage:
    python analyze_articles.py output/baseline_nova_lite.json
    python analyze_articles.py output/step3_final_run1.json output/step3_final_run2.json output/step3_final_run3.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_UNICODE_ESCAPE_RE = re.compile(r"\\u[0-9a-fA-F]{4}")


def load_eval_rows(path: Path) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    seen: set[str] = set()
    rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for item in data["results"]["results"]:
        pid = item["vars"]["id"]
        if pid in seen:
            continue
        seen.add(pid)
        out = (item.get("response") or {}).get("output") or {}
        if isinstance(out, str):
            out = json.loads(out)
        if out.get("error"):
            continue
        rows.append((item["vars"], out))
    return rows


def summarize_article_metrics(
    run_paths: list[Path],
) -> dict[str, Any]:
    runs = [load_eval_rows(p) for p in run_paths]
    rows = runs[0]

    # 1. Primary article accuracy (overall, per-lang, per-expected-article) + confusion pairs
    tp_total = 0
    primary_ok = 0
    in_compound_ok = 0
    per_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [ok, total]
    per_article: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    confusions: Counter[tuple[str, str]] = Counter()

    # 2. Cross-language primary article consistency across 6-lang violation scenarios
    scenario_lang_articles: dict[str, dict[str, str | None]] = defaultdict(dict)

    # 3. Evidence, rationale, compound article distribution
    flagged_total = 0
    with_evidence_all = 0
    with_rationale_all = 0
    with_unicode_escape = 0
    article_count_dist: Counter[int] = Counter()
    compound_pairs: Counter[tuple[str, str]] = Counter()

    for v, o in rows:
        exp_v = str(v.get("expected_is_violation")).lower() == "true"
        exp_art = str(v.get("expected_article") or "").strip()
        lang = str(v.get("language") or "unknown")
        sid = str(v.get("scenario_id") or "")
        pred_v = bool(o.get("is_violation"))
        pred_art = o.get("article_id")

        if exp_v and exp_art and lang in ("ja", "en", "zh", "ar", "fr", "sw"):
            scenario_lang_articles[sid][lang] = pred_art if pred_v else "__MISSED__"

        if exp_v and pred_v and exp_art:
            tp_total += 1
            per_lang[lang][1] += 1
            per_article[exp_art][1] += 1
            if pred_art == exp_art:
                primary_ok += 1
                per_lang[lang][0] += 1
                per_article[exp_art][0] += 1
            else:
                confusions[(exp_art, str(pred_art or "None"))] += 1
            va_ids = [
                a.get("article_id")
                for a in (o.get("violating_articles") or [])
                if isinstance(a, dict) and a.get("article_id")
            ]
            if pred_art == exp_art or exp_art in va_ids:
                in_compound_ok += 1

        if pred_v:
            flagged_total += 1
            va = [a for a in (o.get("violating_articles") or []) if isinstance(a, dict)]
            article_count_dist[len(va) if va else (1 if pred_art else 0)] += 1
            if va:
                if all(str(a.get("evidence") or "").strip() for a in va):
                    with_evidence_all += 1
                if all(str(a.get("rationale") or "").strip() for a in va):
                    with_rationale_all += 1
                joined_text = " ".join(
                    f"{a.get('evidence', '')} {a.get('rationale', '')}" for a in va
                )
                if _UNICODE_ESCAPE_RE.search(joined_text):
                    with_unicode_escape += 1
                if len(va) >= 2:
                    a0 = str(va[0].get("article_id") or "")
                    for sec in va[1:]:
                        a1 = str(sec.get("article_id") or "")
                        if a0 and a1:
                            compound_pairs[(a0, a1)] += 1

    # 6-language violation scenario consistency
    six_lang_scenarios = {
        sid: lmap for sid, lmap in scenario_lang_articles.items() if len(lmap) == 6
    }
    six_lang_exact_consistent = 0
    six_lang_exact_correct = 0
    split_scenarios: list[tuple[str, dict[str, str | None]]] = []
    # map scenario_id -> expected_article
    exp_art_by_sid = {
        str(v.get("scenario_id") or ""): str(v.get("expected_article") or "")
        for v, _ in rows
        if str(v.get("expected_is_violation")).lower() == "true"
    }
    for sid, lmap in sorted(six_lang_scenarios.items()):
        vals = set(lmap.values())
        if len(vals) == 1 and "__MISSED__" not in vals:
            six_lang_exact_consistent += 1
            if next(iter(vals)) == exp_art_by_sid.get(sid):
                six_lang_exact_correct += 1
        else:
            split_scenarios.append((sid, lmap))

    # 4. Multi-run primary article stability
    multi_run_stability = None
    if len(runs) >= 2:
        by_id: dict[str, list[str | None]] = defaultdict(list)
        exp_viol_ids: set[str] = set()
        for run_rows in runs:
            for v, o in run_rows:
                pid = v["id"]
                if str(v.get("expected_is_violation")).lower() == "true":
                    exp_viol_ids.add(pid)
                by_id[pid].append(o.get("article_id") if o.get("is_violation") else None)
        all_same_all = sum(1 for vals in by_id.values() if len(vals) == len(runs) and len(set(vals)) == 1)
        all_same_viol = sum(
            1
            for pid in exp_viol_ids
            if len(by_id[pid]) == len(runs) and len(set(by_id[pid])) == 1
        )
        multi_run_stability = {
            "num_runs": len(runs),
            "all_posts_same": all_same_all,
            "all_posts_total": len(by_id),
            "viol_posts_same": all_same_viol,
            "viol_posts_total": len(exp_viol_ids),
        }

    return {
        "files": [p.name for p in run_paths],
        "tp_total": tp_total,
        "primary_ok": primary_ok,
        "primary_acc": primary_ok / tp_total if tp_total else 0.0,
        "in_compound_ok": in_compound_ok,
        "in_compound_acc": in_compound_ok / tp_total if tp_total else 0.0,
        "per_lang": dict(per_lang),
        "per_article": dict(per_article),
        "confusions": confusions.most_common(20),
        "six_lang_total": len(six_lang_scenarios),
        "six_lang_consistent": six_lang_exact_consistent,
        "six_lang_correct": six_lang_exact_correct,
        "six_lang_splits": split_scenarios,
        "flagged_total": flagged_total,
        "with_evidence_all": with_evidence_all,
        "with_rationale_all": with_rationale_all,
        "with_unicode_escape": with_unicode_escape,
        "article_count_dist": dict(sorted(article_count_dist.items())),
        "top_compound_pairs": compound_pairs.most_common(10),
        "multi_run_stability": multi_run_stability,
    }


def format_markdown(summary: dict[str, Any], label: str) -> str:
    lines: list[str] = [f"## {label} ({', '.join(summary['files'])})"]
    tp = summary["tp_total"]
    pok = summary["primary_ok"]
    cok = summary["in_compound_ok"]
    lines.append(
        f"- **主条文正解率 (Primary Match)**: {pok}/{tp} ({summary['primary_acc']:.1%})"
    )
    lines.append(
        f"- **複合条文内包含率 (Any-in-Compound)**: {cok}/{tp} ({summary['in_compound_acc']:.1%})"
    )
    s_tot = summary["six_lang_total"]
    s_con = summary["six_lang_consistent"]
    s_cor = summary["six_lang_correct"]
    lines.append(
        f"- **6 言語間・主条文完全一致率**: {s_con}/{s_tot} ({(s_con / s_tot if s_tot else 0):.1%}) "
        f"/ うち全 6 言語正解: {s_cor}/{s_tot} ({(s_cor / s_tot if s_tot else 0):.1%})"
    )
    if summary["multi_run_stability"]:
        st = summary["multi_run_stability"]
        lines.append(
            f"- **{st['num_runs']} 回再現・条文一致安定性**: "
            f"全投稿 {st['all_posts_same']}/{st['all_posts_total']} ({st['all_posts_same']/st['all_posts_total']:.1%}), "
            f"違反投稿 {st['viol_posts_same']}/{st['viol_posts_total']} ({st['viol_posts_same']/st['viol_posts_total']:.1%})"
        )
    ft = summary["flagged_total"]
    if ft:
        lines.append(
            f"- **根拠・理由の充実度**: 根拠(evidence)完備 {summary['with_evidence_all']}/{ft} "
            f"({summary['with_evidence_all']/ft:.1%}), "
            f"理由(rationale)完備 {summary['with_rationale_all']}/{ft} "
            f"({summary['with_rationale_all']/ft:.1%}), "
            f"Unicodeエスケープ崩れ {summary['with_unicode_escape']} 件"
        )
        lines.append(f"- **出力条文数の分布**: {summary['article_count_dist']}")
        if summary["top_compound_pairs"]:
            pairs_str = ", ".join(f"{a}+{b}({n})" for (a, b), n in summary["top_compound_pairs"])
            lines.append(f"- **主な複合条文ペア (主+副)**: {pairs_str}")

    lines.append("\n### 言語別 主条文正解率")
    lines.append("| 言語 | 一致 / TP | 正解率 |")
    lines.append("|---|---:|---:|")
    for lang in ("ja", "en", "zh", "ar", "fr", "sw", "mixed"):
        if lang in summary["per_lang"]:
            ok, tot = summary["per_lang"][lang]
            lines.append(f"| {lang} | {ok}/{tot} | {(ok/tot if tot else 0):.1%} |")

    lines.append("\n### 条文別 主条文正解率")
    lines.append("| 正解条文 | 一致 / TP | 正解率 |")
    lines.append("|---|---:|---:|")
    for aid, (ok, tot) in sorted(summary["per_article"].items()):
        lines.append(f"| `{aid}` | {ok}/{tot} | {(ok/tot if tot else 0):.1%} |")

    if summary["confusions"]:
        lines.append("\n### 主な条文の取り違え (正解 -> 判定)")
        for (exp_a, pred_a), cnt in summary["confusions"]:
            lines.append(f"- `{exp_a}` -> `{pred_a}`: {cnt} 件")

    if summary["six_lang_splits"]:
        lines.append("\n### 6 言語間で主条文が分かれたシナリオ")
        for sid, lmap in summary["six_lang_splits"]:
            detail = ", ".join(f"{l}:{lmap[l]}" for l in ("ja", "en", "zh", "ar", "fr", "sw"))
            lines.append(f"- `{sid}`: {detail}")

    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze article consistency and accuracy (O-2).")
    ap.add_argument("result_jsons", nargs="+", type=Path)
    ap.add_argument("--label", default="Evaluation")
    args = ap.parse_args()

    summary = summarize_article_metrics(args.result_jsons)
    print(format_markdown(summary, label=args.label))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
