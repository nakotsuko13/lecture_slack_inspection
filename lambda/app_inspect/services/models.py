from dataclasses import dataclass, field
from typing import Literal

Severity = Literal["low", "medium", "high"]
InspectEventKind = Literal["new_message", "edited_message"]


@dataclass(frozen=True)
class ModerationResult:
    is_violation: bool
    severity: Severity
    categories: list[str]
    rationale: str
    recommended_reply: str
    confidence: float = 0.0
    article_id: str | None = None
    method: str | None = None
    warning_score: int | None = None
    detected_language: str | None = None
    translation_ja: str | None = None
    violating_articles: list[dict] = field(default_factory=list)
    is_error: bool = False


@dataclass(frozen=True)
class InspectEvent:
    kind: InspectEventKind
    team_id: str
    channel_id: str
    user_id: str
    message_ts: str
    text: str
    event_ts: str | None = None
    previous_text: str | None = None
    editor_user_id: str | None = None


@dataclass(frozen=True)
class SlackIdentity:
    profile_name: str
    channel_name: str
    workspace_name: str


def normalize_result(raw: dict) -> ModerationResult:
    is_violation = bool(raw.get("is_violation", False))
    severity = str(raw.get("severity", "low")).lower()
    if severity not in ("low", "medium", "high"):
        severity = "low"

    categories = raw.get("categories") or []
    if not isinstance(categories, list):
        categories = [str(categories)]
    categories = [str(x) for x in categories][:8]

    rationale = str(raw.get("rationale", ""))[:800]

    recommended_reply = str(raw.get("recommended_reply", "")).strip()[:600]
    if not recommended_reply:
        recommended_reply = (
            "この投稿はガイドラインに抵触する可能性があります。"
            "内容をご確認の上、削除または修正をお願いします。"
        )

    method = raw.get("method")
    if method is not None:
        method = str(method).strip() or None

    raw_score = raw.get("warning_score")
    warning_score: int | None = None
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        warning_score = max(0, min(100, int(round(raw_score))))

    raw_lang = raw.get("detected_language")
    detected_language = str(raw_lang).strip().lower() if isinstance(raw_lang, str) and raw_lang.strip() else None

    raw_trans = raw.get("translation_ja")
    translation_ja = str(raw_trans).strip()[:1000] if isinstance(raw_trans, str) and raw_trans.strip() else None

    raw_va = raw.get("violating_articles")
    violating_articles = [item for item in raw_va if isinstance(item, dict)] if isinstance(raw_va, list) else []

    is_error = raw.get("is_error") is True

    return ModerationResult(
        is_violation=is_violation,
        severity=severity,  # type: ignore[arg-type]
        categories=categories,
        rationale=rationale,
        recommended_reply=recommended_reply,
        confidence=raw.get("confidence", 0.0),
        article_id=raw.get("article_id"),
        method=method,
        warning_score=warning_score,
        detected_language=detected_language,
        translation_ja=translation_ja,
        violating_articles=violating_articles,
        is_error=is_error,
    )


def severity_rank(sev: Severity) -> int:
    return {"low": 0, "medium": 1, "high": 2}[sev]