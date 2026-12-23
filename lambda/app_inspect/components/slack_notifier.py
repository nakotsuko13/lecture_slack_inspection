from __future__ import annotations

from typing import Any

from common.observability import log_error
from common.template_manager import get_template_options

from .slack_builder import encode_alert_button_value
from .slack_ui import build_inspection_error_alert_blocks, build_violation_alert_blocks
from ..services.models import ModerationResult, SlackIdentity


def _as_non_empty_str(value: object) -> str | None:
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return None


def _truncate_text(text: str, limit: int = 180) -> str:
    normalized = " ".join((text or "").split())
    if not normalized:
        return "（空）"
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1] + "…"


def _load_warning_template_options(context: Any, cfg: Any) -> list[tuple[str, str]] | None:
    notion_template_db_id = _as_non_empty_str(getattr(cfg, "notion_template_db_id", None))
    if not notion_template_db_id:
        return None

    try:
        raw_options = get_template_options(cfg.notion_api_key, notion_template_db_id)
        if not raw_options:
            return None

        options = [
            (o["name"], o["page_id"])
            for o in raw_options
            if o.get("usage") == "警告"
        ]
        return options or None
    except Exception as e:
        log_error(context, action="fetch_template_options", error=e)
        return None


def send_new_violation_alert(
    *,
    context: Any,
    slack_client: Any,
    cfg: Any,
    trace_id: str,
    identity: SlackIdentity,
    raw_user_id: str,
    raw_channel_id: str,
    message_ts: str,
    post_text: str,
    post_link: str | None,
    notion_page_id: str | None,
    article_display_name: str | None,
    result: ModerationResult,
) -> dict:
    button_value = encode_alert_button_value(
        notion_page_id=_as_non_empty_str(notion_page_id),
        trace_id=trace_id,
        origin_channel=raw_channel_id,
        origin_ts=message_ts,
        reason=result.rationale,
        article_id=article_display_name,
    )

    if cfg.use_mock_openai:
        detection_method = "Mock"
        confidence_for_ui = None
    else:
        raw_method = getattr(result, "method", None)
        detection_method = raw_method if isinstance(raw_method, str) and raw_method else "LLM"
        if detection_method == "LLM" or detection_method.startswith(("Bedrock", "Decisions")):
            confidence_for_ui = result.confidence
        else:
            confidence_for_ui = None

    raw_warning_score = getattr(result, "warning_score", None)
    warning_score = (
        int(raw_warning_score)
        if isinstance(raw_warning_score, (int, float)) and not isinstance(raw_warning_score, bool)
        else None
    )
    raw_threshold = getattr(cfg, "warn_threshold", None)
    warn_threshold = (
        int(raw_threshold)
        if isinstance(raw_threshold, int) and not isinstance(raw_threshold, bool)
        else None
    )
    raw_lang = getattr(result, "detected_language", None)
    detected_language = raw_lang if isinstance(raw_lang, str) and raw_lang.strip() else None
    raw_trans = getattr(result, "translation_ja", None)
    translation_ja = raw_trans if isinstance(raw_trans, str) and raw_trans.strip() else None
    raw_vas = getattr(result, "violating_articles", None)
    violating_articles = raw_vas if isinstance(raw_vas, list) else None

    template_options = _load_warning_template_options(context, cfg)

    blocks = build_violation_alert_blocks(
        author_user_id=(raw_user_id or None),
        author_display=(identity.profile_name or None),
        origin_channel_id=raw_channel_id,
        post_link=post_link,
        post_ts=message_ts,
        post_text=post_text,
        detection_method=detection_method,
        confidence=confidence_for_ui,
        rationale=result.rationale,
        guideline_article=article_display_name,
        categories=result.categories,
        button_value=button_value,
        warning_template_options=template_options,
        warning_score=warning_score,
        warn_threshold=warn_threshold,
        detected_language=detected_language,
        translation_ja=translation_ja,
        violating_articles=violating_articles,
    )

    return slack_client.chat_postMessage(
        channel=cfg.alert_private_channel_id,
        text="〖違反検知アラート〗",
        blocks=blocks,
    )


def send_inspection_error_alert(
    *,
    slack_client: Any,
    cfg: Any,
    identity: SlackIdentity,
    raw_user_id: str,
    raw_channel_id: str,
    message_ts: str,
    post_text: str,
    post_link: str | None,
    error_detail: str,
) -> dict:
    blocks = build_inspection_error_alert_blocks(
        author_user_id=(raw_user_id or None),
        author_display=(identity.profile_name or None),
        origin_channel_id=raw_channel_id,
        post_link=post_link,
        post_ts=message_ts,
        post_text=post_text,
        error_detail=error_detail,
    )
    return slack_client.chat_postMessage(
        channel=cfg.alert_private_channel_id,
        text="⚠️ 違反判定エラー（要目視確認）",
        blocks=blocks,
    )


def send_edit_still_violation_reply(
    *,
    slack_client: Any,
    admin_channel_id: str,
    admin_message_ts: str,
    previous_text: str,
    current_text: str,
    post_link: str | None,
) -> None:
    link_line = f"\n投稿リンク: {post_link}" if post_link else ""
    slack_client.chat_postMessage(
        channel=admin_channel_id,
        thread_ts=admin_message_ts,
        text=(
            "投稿が編集されました。"
            f"{link_line}"
        ),
    )


def send_edit_closed_reply(
    *,
    slack_client: Any,
    admin_channel_id: str,
    admin_message_ts: str,
    previous_text: str,
    current_text: str,
    post_link: str | None,
) -> None:
    link_line = f"\n投稿リンク: {post_link}" if post_link else ""
    slack_client.chat_postMessage(
        channel=admin_channel_id,
        thread_ts=admin_message_ts,
        text=(
            "投稿が編集され、違反ではなくなったため対応終了にしました。"
            f"{link_line}"
        ),
    )