from typing import Optional
from openai import OpenAI
from .models import ModerationResult, normalize_result
from .violation_detector import ViolationDetector



def _confidence_to_severity(confidence: float) -> str:
    """確信度をseverityレベルに変換"""
    if confidence >= 0.8:
        return "high"
    if confidence >= 0.5:
        return "medium"
    return "low"


def run_moderation(
    client: Optional[OpenAI],
    model: str,
    message_text: str,
    extra_articles: Optional[list] = None,
    bedrock_client=None,
) -> ModerationResult:
    """違反検出: 全条文 (articles.json + extra_articles) を LLM に渡して判定。

    extra_articles は WS ローカルルール条文 (Notion 条文マスタ DB の workspace 列で
    紐付いた条文) を想定。
    """
    try:
        detector_kwargs = {
            "openai_client": client,
            "judge_model": model,
        }
        if bedrock_client is not None:
            detector_kwargs["bedrock_client"] = bedrock_client
        detector = ViolationDetector(**detector_kwargs)
        result = detector.detect(message_text, extra_articles=extra_articles)

        violating_articles = getattr(result, "violating_articles", None)
        if not isinstance(violating_articles, list):
            violating_articles = []

        categories: list[str] = []
        if result.category:
            categories.append(result.category)
        for item in violating_articles:
            if isinstance(item, dict):
                cat = item.get("category")
                if isinstance(cat, str) and cat and cat not in categories:
                    categories.append(cat)

        warning_score = getattr(result, "warning_score", None)
        if not isinstance(warning_score, (int, float)) or isinstance(warning_score, bool):
            warning_score = None

        detected_language = getattr(result, "detected_language", None)
        if not isinstance(detected_language, str):
            detected_language = None

        translation_ja = getattr(result, "translation_ja", None)
        if not isinstance(translation_ja, str):
            translation_ja = None

        is_error = getattr(result, "is_error", False) is True

        return normalize_result({
            "is_violation": result.is_violation,
            "severity": _confidence_to_severity(result.confidence),
            "categories": categories,
            "rationale": result.reason,
            "recommended_reply": "",
            "confidence": result.confidence,
            "article_id": result.article_id,
            "method": result.method,
            "warning_score": warning_score,
            "detected_language": detected_language,
            "translation_ja": translation_ja,
            "violating_articles": violating_articles,
            "is_error": is_error,
        })
    except Exception as e:
        print(f"Detection error: {e}")
        return normalize_result({
            "is_violation": False,
            "rationale": f"Error: {e}",
            "method": None,
            "is_error": True,
        })
