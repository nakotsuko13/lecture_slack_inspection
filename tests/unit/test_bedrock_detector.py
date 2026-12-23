import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app_inspect.services.moderation import run_moderation
from app_inspect.services.violation_detector import (
    ViolationDetector,
    _DECISION_TEXT_PLACEHOLDER,
    _extract_json_object,
    _is_bedrock_model,
)


@pytest.fixture
def tmp_articles_file(tmp_path):
    articles_data = {
        "articles": [
            {
                "id": "11-v",
                "article": "第11条(v)",
                "content": "宗教・マルチ商法等の勧誘行為",
                "category": "勧誘行為",
            },
            {
                "id": "11-xiii",
                "article": "第11条(xiii)",
                "content": "外部コミュニティへの勧誘や宣伝広告",
                "category": "宣伝・勧誘",
            },
            {
                "id": "11-xvi",
                "article": "第11条(xvi)",
                "content": "その他不適切な行為",
                "category": "不適切行為",
            },
            {
                "id": "course-8-iv",
                "article": "受講規約第8条(iv)",
                "content": "不正な手段による受講",
                "category": "不正受講",
            },
        ]
    }
    file_path = tmp_path / "test_articles.json"
    file_path.write_text(json.dumps(articles_data, ensure_ascii=False), encoding="utf-8")
    return str(file_path)


def _make_converse_response(payload: dict | str, in_tok: int = 100, out_tok: int = 30) -> dict:
    text = json.dumps(payload, ensure_ascii=False) if isinstance(payload, dict) else payload
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": in_tok, "outputTokens": out_tok, "totalTokens": in_tok + out_tok},
    }


@pytest.mark.parametrize(
    "model_name,expected",
    [
        ("us.amazon.nova-lite-v1:0", True),
        ("us.amazon.nova-micro-v1:0", True),
        ("amazon.nova-lite-v1:0", True),
        ("apac.amazon.nova-micro-v1:0", True),
        ("gpt-6-luna", False),
        ("gpt-4o-mini", False),
        ("", False),
    ],
)
def test_is_bedrock_model(model_name, expected):
    assert _is_bedrock_model(model_name) is expected


def test_auto_mode_resolves_to_bedrock_for_nova(tmp_articles_file, monkeypatch):
    monkeypatch.delenv("DETECTION_MODE", raising=False)
    br = MagicMock()
    det = ViolationDetector(
        openai_client=None,
        judge_model="us.amazon.nova-lite-v1:0",
        articles_path=tmp_articles_file,
        bedrock_client=br,
    )
    assert det.detection_mode == "bedrock"


@pytest.mark.parametrize(
    "raw_text,expected",
    [
        ('{"decision": "safe", "candidates": ["11-xvi"], "reason": "ok"}', {"decision": "safe", "candidates": ["11-xvi"], "reason": "ok"}),
        ('```json\n{"decision": "warn", "candidates": ["11-xiii"], "reason": "spam"}\n```', {"decision": "warn", "candidates": ["11-xiii"], "reason": "spam"}),
        ('判定結果はこちらです:\n{"article_id": "11-v", "reason": "勧誘"} 以上', {"article_id": "11-v", "reason": "勧誘"}),
    ],
)
def test_extract_json_object(raw_text, expected):
    assert _extract_json_object(raw_text) == expected


def test_bedrock_baseline_warn_two_stage_flow(tmp_articles_file):
    br = MagicMock()
    br.converse.side_effect = [
        _make_converse_response(
            {"decision": "warn", "candidates": ["11-xiii", "11-v", "11-xvi"], "reason": "外部グループ勧誘"}
        ),
        _make_converse_response(
            {"article_id": "11-xiii", "reason": "外部チャットグループへの招待リンクを貼っているため。"}
        ),
    ]

    det = ViolationDetector(
        openai_client=None,
        judge_model="us.amazon.nova-lite-v1:0",
        articles_path=tmp_articles_file,
        detection_mode="bedrock",
        bedrock_client=br,
    )
    res = det.detect("Join my WhatsApp group!")

    assert br.converse.call_count == 2
    call1_prompt = br.converse.call_args_list[0].kwargs["messages"][0]["content"][0]["text"]
    assert "Join my WhatsApp group!" in call1_prompt
    assert _DECISION_TEXT_PLACEHOLDER not in call1_prompt
    assert br.converse.call_args_list[0].kwargs["modelId"] == "us.amazon.nova-lite-v1:0"

    assert res.is_violation is True
    assert res.confidence == 0.8
    assert res.method == "Bedrock"
    assert res.article_id == "11-xiii"
    assert res.category == "宣伝・勧誘"
    assert res.candidates == ["11-xiii", "11-v", "11-xvi"]
    assert "[11-xiii 第11条(xiii)] [bedrock]" in res.reason


def test_bedrock_baseline_safe_skips_stage2(tmp_articles_file):
    br = MagicMock()
    br.converse.return_value = _make_converse_response(
        {"decision": "safe", "candidates": ["11-xiii", "11-xvi"], "reason": "挨拶のみ"}
    )

    det = ViolationDetector(
        openai_client=None,
        judge_model="us.amazon.nova-micro-v1:0",
        articles_path=tmp_articles_file,
        detection_mode="bedrock",
        bedrock_client=br,
    )
    res = det.detect("Hello everyone, nice to meet you!")

    assert br.converse.call_count == 1
    assert res.is_violation is False
    assert res.confidence == 0.2
    assert res.method == "Bedrock"
    assert res.article_id is None
    assert res.candidates == ["11-xiii", "11-xvi"]
    assert res.reason == "[bedrock] 挨拶のみ"


def test_bedrock_baseline_candidate_sanitization_and_invalid_stage2_fallback(tmp_articles_file):
    br = MagicMock()
    br.converse.side_effect = [
        _make_converse_response(
            '```json\n{"decision": "warn", "candidates": ["unknown", "11-v", "11-v", "11-xiii"], "reason": "勧誘"}\n```'
        ),
        _make_converse_response(
            {"article_id": "non-existent", "reason": "理由"}
        ),
    ]

    det = ViolationDetector(
        openai_client=None,
        judge_model="us.amazon.nova-lite-v1:0",
        articles_path=tmp_articles_file,
        detection_mode="bedrock",
        bedrock_client=br,
    )
    res = det.detect("マルチ商法に誘う投稿")

    assert res.is_violation is True
    assert res.article_id == "11-v"
    assert res.candidates == ["11-v", "11-xiii"]


def test_bedrock_baseline_stage1_error_returns_llm_error_prefix(tmp_articles_file):
    br = MagicMock()
    br.converse.side_effect = RuntimeError("Bedrock throttling")

    det = ViolationDetector(
        openai_client=None,
        judge_model="us.amazon.nova-lite-v1:0",
        articles_path=tmp_articles_file,
        detection_mode="bedrock",
        bedrock_client=br,
    )
    res = det.detect("テスト投稿")

    assert res.is_violation is False
    assert res.confidence == 0.0
    assert res.article_id is None
    assert res.method == "Bedrock"
    assert res.reason.startswith("LLM判定エラー:")


def test_bedrock_baseline_stage2_exception_falls_back_to_first_candidate(tmp_articles_file):
    br = MagicMock()
    br.converse.side_effect = [
        _make_converse_response(
            {"decision": "warn", "candidates": ["course-8-iv", "11-xvi"], "reason": "解答共有"}
        ),
        RuntimeError("Stage 2 timeout"),
    ]

    det = ViolationDetector(
        openai_client=None,
        judge_model="us.amazon.nova-lite-v1:0",
        articles_path=tmp_articles_file,
        detection_mode="bedrock",
        bedrock_client=br,
    )
    res = det.detect("宿題の答えを教えてください")

    assert res.is_violation is True
    assert res.article_id == "course-8-iv"
    assert res.category == "不正受講"
    assert "[course-8-iv 受講規約第8条(iv)] [bedrock] 解答共有" in res.reason


def test_run_moderation_supports_bedrock_client(monkeypatch):
    monkeypatch.setenv("DETECTION_MODE", "bedrock")
    br = MagicMock()
    br.converse.return_value = _make_converse_response(
        {"decision": "safe", "candidates": ["11-xvi"], "reason": "問題なし"}
    )
    res = run_moderation(
        client=None,
        model="us.amazon.nova-micro-v1:0",
        message_text="よろしくお願いします",
        bedrock_client=br,
    )
    assert res.is_violation is False
    assert res.method == "Bedrock"


def test_harness_cost_calculation_for_bedrock_models():
    eval_dir = str(Path(__file__).resolve().parents[2] / "evals" / "promptfoo")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)
    import harness

    calls = [
        {"api": "bedrock", "model": "us.amazon.nova-lite-v1:0", "in": 2000, "cached": 0, "cache_write": 0, "out": 100},
        {"api": "bedrock", "model": "us.amazon.nova-micro-v1:0", "in": 2000, "cached": 1000, "cache_write": 0, "out": 100},
    ]
    expected_lite = (2000 * 0.06 + 100 * 0.24) / 1e6
    expected_micro = (2000 * 0.035 + 1000 * 0.00875 + 100 * 0.14) / 1e6
    assert harness.cost_of(calls) == pytest.approx(expected_lite + expected_micro)
