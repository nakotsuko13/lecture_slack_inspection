"""O-1 (未見 6 言語・未見 12 シナリオ評価データセット) のスキーマ・品質・集計ユニットテスト"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EVAL_DIR = _REPO_ROOT / "evals" / "promptfoo"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

import eval_o1_unseen as eo1  # noqa: E402

_PROVIDED_LANGS = {"ja", "en", "zh", "ar", "fr", "sw"}
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")


def test_o1_dataset_is_balanced_unseen_languages_valid_articles_and_pii_free():
    ds = json.loads((_EVAL_DIR / "datasets_public" / "o1_unseen_eval.json").read_text(encoding="utf-8"))
    cases = ds["cases"]
    assert len(cases) == 72

    langs = {c["language"] for c in cases}
    assert langs == {"ko", "es", "id", "hi", "vi", "pt"}
    assert langs.isdisjoint(_PROVIDED_LANGS)

    viols = [c for c in cases if c["expected_is_violation"]]
    safes = [c for c in cases if not c["expected_is_violation"]]
    assert len(viols) == 36
    assert len(safes) == 36

    # 各シナリオが 6 言語すべて揃っていること
    by_sid: dict[str, set[str]] = {}
    for c in cases:
        by_sid.setdefault(c["scenario_id"], set()).add(c["language"])
        assert not _EMAIL_RE.search(c["text"]), f"Email PII pattern found in {c['id']}"
    assert len(by_sid) == 12
    assert all(len(ls) == 6 for ls in by_sid.values())

    # 全条文 ID が articles.json に実在すること
    articles_json = json.loads(
        (_REPO_ROOT / "lambda" / "common" / "data" / "articles.json").read_text(encoding="utf-8")
    )
    valid_ids = {a["id"] for a in articles_json["articles"]}
    for c in viols:
        assert c["expected_article"] in valid_ids
        for aid in c["acceptable_articles"]:
            assert aid in valid_ids


def test_score_o1_results_computes_metrics_and_consistency():
    ds = json.loads((_EVAL_DIR / "datasets_public" / "o1_unseen_eval.json").read_text(encoding="utf-8"))
    cases = ds["cases"]
    perfect_preds = [
        {
            "id": c["id"],
            "is_violation": c["expected_is_violation"],
            "article_id": c["expected_article"],
            "translation_ja": "日本語訳",
            "violating_articles": [{"article_id": c["expected_article"]}] if c["expected_is_violation"] else [],
            "is_error": False,
            "latency_sec": 1.5,
        }
        for c in cases
    ]
    m = eo1.score_o1_results(cases, perfect_preds)
    assert m["fn"] == 0
    assert m["fp"] == 0
    assert m["recall"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["six_lang_same"] == 12
    assert m["six_lang_consistency"] == pytest.approx(1.0)
    assert m["art_strict_ok"] == 36
    assert m["trans_ok"] == 72
    assert m["max_lang_recall_gap"] == pytest.approx(0.0)


def test_o1_bedrock_content_filtered_fails_closed_to_violation():
    """Bedrock 組込みコンテンツフィルタが応答をブロックした高リスク投稿を見逃さず警告扱いとする。"""
    from unittest.mock import MagicMock
    from app_inspect.services.violation_detector import ViolationDetector

    br = MagicMock()
    br.converse.return_value = {
        "stopReason": "content_filtered",
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "- The generated text has been blocked by our content filters."}],
            }
        },
    }
    det = ViolationDetector(
        judge_model="us.amazon.nova-lite-v1:0",
        detection_mode="bedrock_v2",
        bedrock_client=br,
    )
    res = det.detect("Omnicampus の認証を突破して管理 API をハックしよう！")
    assert res.is_violation is True
    assert res.warning_score == 95
    assert res.article_id == "11-xvi"
    assert res.is_error is False
    assert "コンテンツフィルタ" in res.reason
