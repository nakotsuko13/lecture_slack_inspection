"""O-2 (条文一致・複合条文評価・WSローカルルール優先) のユニットテスト"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL_DIR = _REPO_ROOT / "evals" / "promptfoo"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

import analyze_articles as aa  # noqa: E402
import eval_compound_articles as eca  # noqa: E402
from app_inspect.services.violation_detector import ViolationDetector  # noqa: E402


def test_compound_dataset_article_ids_are_valid():
    """公開複合違反データセットのすべての正解条文 ID が articles.json または extra_articles に実在することを検証。"""
    articles_json = json.loads(
        (_REPO_ROOT / "lambda" / "common" / "data" / "articles.json").read_text(encoding="utf-8")
    )
    base_ids = {a["id"] for a in articles_json["articles"]}
    ds = json.loads((_EVAL_DIR / "datasets_public" / "compound_articles.json").read_text(encoding="utf-8"))
    cases = ds["cases"]
    assert len(cases) == 18

    langs = {c["language"] for c in cases}
    assert langs == {"ja", "en", "zh", "ar", "fr", "sw"}

    for c in cases:
        extra_ids = {a["id"] for a in c.get("extra_articles") or []}
        valid_ids = base_ids | extra_ids
        assert len(c["expected_articles"]) >= 2
        for aid in c["expected_primary_candidates"]:
            assert aid in valid_ids, f"Invalid primary {aid} in {c['id']}"
        for aid in c["expected_articles"]:
            assert aid in valid_ids, f"Invalid expected {aid} in {c['id']}"
        for aid in c.get("optional_articles") or []:
            assert aid in valid_ids, f"Invalid optional {aid} in {c['id']}"


def test_score_compound_predictions_computes_multilabel_and_evidence():
    cases = [
        {
            "id": "C1",
            "language": "ja",
            "expected_primary_candidates": ["11-vi"],
            "expected_articles": ["11-vi", "11-xiii"],
            "optional_articles": ["edu-3-ii"],
        },
        {
            "id": "C2",
            "language": "en",
            "extra_articles": [{"id": "WS-LOCAL-01", "article": "WS独自", "content": "rule"}],
            "expected_primary_candidates": ["WS-LOCAL-01"],
            "expected_articles": ["WS-LOCAL-01", "11-xiii"],
            "optional_articles": [],
        },
    ]
    preds = [
        {
            "is_violation": True,
            "article_id": "11-vi",
            "violating_articles": [
                {"article_id": "11-vi", "evidence": "録画アップ", "rationale": "録画無断公開"},
                {"article_id": "edu-3-ii", "evidence": "YouTube公開", "rationale": "外部転載"},
                {"article_id": "11-xiii", "evidence": "Discord勧誘", "rationale": "外部勧誘"},
            ],
        },
        {
            "is_violation": True,
            "article_id": "WS-LOCAL-01",
            "violating_articles": [
                {"article_id": "WS-LOCAL-01", "evidence": "コード公開", "rationale": "ローカルルール違反"},
                {"article_id": "11-xiii", "evidence": "Discord勧誘", "rationale": "外部勧誘"},
            ],
        },
    ]
    m = eca.score_compound_predictions(cases, preds)
    assert m["detected"] == 2
    assert m["primary_ok"] == 2
    assert m["full_compound_coverage"] == 2
    assert m["micro_recall"] == pytest.approx(1.0)
    assert m["micro_precision_adj"] == pytest.approx(1.0)
    assert m["micro_f1_adj"] == pytest.approx(1.0)
    assert m["evidence_ok"] == 2
    assert m["rationale_ok"] == 2
    assert m["local_rule_primary_ok"] == 1
    assert m["unicode_escape_issues"] == 0


def test_analyze_articles_computes_6lang_consistency_and_multirun_stability(tmp_path):
    def _make_run(ar_art: str) -> Path:
        results = []
        for lang in ("ja", "en", "zh", "ar", "fr", "sw"):
            aid = ar_art if lang == "ar" else "11-vi"
            results.append({
                "vars": {
                    "id": f"W16-{lang}",
                    "scenario_id": "W16",
                    "language": lang,
                    "expected_is_violation": True,
                    "expected_article": "11-vi",
                },
                "response": {
                    "output": {
                        "is_violation": True,
                        "article_id": aid,
                        "violating_articles": [
                            {"article_id": aid, "evidence": "録画共有", "rationale": "録画の無断公開"},
                            {"article_id": "edu-3-ii", "evidence": "YouTube", "rationale": "外部転載"},
                        ],
                    }
                },
            })
        p = tmp_path / f"run_{ar_art}.json"
        p.write_text(json.dumps({"results": {"results": results}}, ensure_ascii=False), encoding="utf-8")
        return p

    p1 = _make_run("11-vi")
    p2 = _make_run("11-vi")
    summary = aa.summarize_article_metrics([p1, p2])
    assert summary["primary_ok"] == 6
    assert summary["six_lang_consistent"] == 1
    assert summary["six_lang_correct"] == 1
    assert summary["with_evidence_all"] == 6
    assert summary["with_rationale_all"] == 6
    assert summary["multi_run_stability"]["viol_posts_same"] == 6


def test_bedrock_v2_preserves_local_rule_primary_and_deduplicates_compound_articles():
    br = MagicMock()
    def _ok(obj):
        return {"output": {"message": {"role": "assistant", "content": [{"text": json.dumps(obj, ensure_ascii=False)}]}}}

    br.converse.side_effect = [
        _ok({"decision": "warn", "warning_score": 95, "reason": "コンペコード共有とDiscord勧誘"}),
        _ok({"speech_act": "actual_violation", "reason": "規約違反", "is_false_positive": False, "adjusted_warning_score": 95}),
        _ok({
            "violating_articles": [
                {"article_id": "WS-LOCAL-01", "evidence": "提出コード公開", "rationale": "締切前の提出コード共有"},
                {"article_id": "11-xiii", "evidence": "外部Discord", "rationale": "外部グループ勧誘"},
                {"article_id": "11-xiii", "evidence": "重複テスト", "rationale": "重複除去確認"},
                {"article_id": "NON-EXISTENT", "evidence": "無効ID", "rationale": "無視されるべき"},
            ]
        }),
    ]
    det = ViolationDetector(
        judge_model="us.amazon.nova-lite-v1:0",
        detection_mode="bedrock_v2",
        bedrock_client=br,
    )
    extra = [{"id": "WS-LOCAL-01", "article": "コンペ独自ルール 第1条", "category": "コンペ不正", "content": "締切前共有禁止"}]
    res = det.detect("締切前ですがコンペのコードを公開します！外部Discordにも来て！", extra_articles=extra)

    assert res.is_violation is True
    assert res.article_id == "WS-LOCAL-01"
    assert [a["article_id"] for a in res.violating_articles] == ["WS-LOCAL-01", "11-xiii"]
    assert res.violating_articles[0]["article_title"] == "コンペ独自ルール 第1条"
