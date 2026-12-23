import base64
import hashlib
import json
import os
import time
from typing import Any, Callable

import boto3
from openai import OpenAI
from slack_sdk import WebClient
from slack_sdk.signature import SignatureVerifier

from common.health import write_health
from common.notion_client import NotionClient
from common.observability import Timer, build_context, emit_metric, log_error, log_info

from .components.slack_event_parser import parse_slack_message_event
from .services.config import load_config, load_signing_secret
from .services.inspection_flow import handle_edited_message, handle_new_message
from .services.moderation import run_moderation
from .services.models import ModerationResult
from .services.violation_detector import _is_bedrock_model

SERVICE = "app_inspect"

# Lambda コンテナ内 TTL キャッシュ (ISS-34: 通常投稿ごとの Notion ローカルルール取得負荷を削減)
_LOCAL_RULES_CACHE: dict[tuple[str, str], tuple[float, list]] = {}


def clear_local_rules_cache() -> None:
    _LOCAL_RULES_CACHE.clear()


def _fetch_local_rules_with_cache(
    context: Any, cfg: Any, notion: NotionClient, team_id: str,
) -> list:
    raw_ttl = getattr(cfg, "local_rules_cache_ttl_seconds", 0)
    ttl = int(raw_ttl) if isinstance(raw_ttl, (int, float)) and not isinstance(raw_ttl, bool) else 0
    cache_key = (team_id, str(getattr(cfg, "notion_articles_db_id", "") or ""))
    now = time.monotonic()

    if ttl > 0 and cache_key in _LOCAL_RULES_CACHE:
        expires_at, cached_rules = _LOCAL_RULES_CACHE[cache_key]
        if now < expires_at:
            log_info(
                context,
                action="local_rules_cache_hit",
                team_id=team_id,
                count=len(cached_rules),
            )
            return list(cached_rules)

    extra_articles: list = []
    try:
        ws_page_id = notion.query_workspace_page_id(team_id)
        if ws_page_id:
            extra_articles = notion.query_workspace_local_rules(ws_page_id)
            log_info(
                context, action="local_rules_fetched",
                team_id=team_id, count=len(extra_articles),
            )
        else:
            log_info(
                context, action="local_rules_skipped",
                team_id=team_id, reason="no_ws_page_id",
            )
        if ttl > 0:
            _LOCAL_RULES_CACHE[cache_key] = (now + ttl, list(extra_articles))
    except Exception as e:
        log_error(context, action="fetch_local_rules", error=e)
    return extra_articles


def _decode_body(event: dict) -> str:
    body = event.get("body", "") or ""
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    return body


def _build_moderation_executor(
    context: Any, cfg: Any, notion: NotionClient, team_id: str,
) -> Callable[[str], ModerationResult]:
    def _moderate(text: str) -> ModerationResult:
        log_info(context, action="start_moderation", text_length=len(text))
        inference_timer = Timer()

        if cfg.use_mock_openai:
            is_mock_violation = "違反" in text
            result = ModerationResult(
                is_violation=is_mock_violation,
                severity="medium",
                categories=["mock_test"],
                rationale="[MOCK] 違反ワード検知",
                recommended_reply="[MOCK] 削除を推奨します",
                confidence=0.9,
                article_id="mock_article_123",
                method="Mock",
            )
        else:
            # WS ローカルルール条文を Notion から取得 (TTL キャッシュ対応・失敗しても本体処理は続行)
            extra_articles = _fetch_local_rules_with_cache(context, cfg, notion, team_id)

            raw_mode = getattr(cfg, "detection_mode", "")
            det_mode = raw_mode.strip().lower() if isinstance(raw_mode, str) else ""
            model_name = cfg.openai_model if isinstance(cfg.openai_model, str) else ""
            use_bedrock = det_mode.startswith("bedrock") or _is_bedrock_model(model_name)

            openai_client = None if use_bedrock else OpenAI(api_key=cfg.openai_api_key)
            log_info(context, action="info_text", text=text[:20]) # 違反対象のメッセージ最初の20文字を記録

            result = run_moderation(
                openai_client,
                cfg.openai_model,
                text,
                extra_articles=extra_articles,
            )

        emit_metric(context, "InferenceLatencyMs", inference_timer.ms(), unit="Milliseconds")
        if getattr(result, "is_error", False) is True:
            # O-4 / ISS-01: 判定エラーを黙殺せず必ず構造化エラーログ＋メトリクスに記録する
            log_error(
                context,
                action="detection_error",
                error=RuntimeError(result.rationale or "detection_error"),
            )
            emit_metric(context, "DetectionError", 1)
        return result

    return _moderate


def _enqueue_slack_event_to_sqs(queue_url: str, body_json: dict, inspect_event: Any) -> dict:
    """Slack 3秒タイムアウト(ISS-03)およびバースト負荷(課題5)対策としてSQSへ非同期投入する。"""
    sqs = boto3.client("sqs")
    payload = json.dumps(body_json, ensure_ascii=False)
    send_kwargs: dict[str, Any] = {
        "QueueUrl": queue_url,
        "MessageBody": payload,
    }
    if queue_url.endswith(".fifo"):
        dedup_seed = f"{inspect_event.team_id}:{inspect_event.channel_id}:{inspect_event.message_ts}:{inspect_event.kind}:{inspect_event.event_ts or ''}"
        send_kwargs["MessageGroupId"] = inspect_event.team_id
        send_kwargs["MessageDeduplicationId"] = hashlib.sha256(dedup_seed.encode("utf-8")).hexdigest()[:64]
    return sqs.send_message(**send_kwargs)


def _process_slack_event_body(body_json: dict, context: Any) -> dict:
    team_id = body_json.get("team_id") or context.slack_team_id
    if not team_id:
        log_info(context, action="missing_team_id", result="fail")
        return {"statusCode": 400, "body": "missing team_id"}

    inspect_event = parse_slack_message_event(body_json, default_team_id=team_id)
    if inspect_event is None:
        return {"statusCode": 200, "body": "ignored"}

    cfg = load_config(team_id)
    slack_client = WebClient(token=cfg.slack_bot_token)

    # 運営者 (松尾研スタッフ) の投稿は監視対象外 (O-4 / ISS-09: users.info 失敗時は見逃し防止のため監視続行)
    user_id = body_json.get("event", {}).get("user")
    if user_id:
        staff_user_ids = {
            uid.strip()
            for uid in os.getenv("STAFF_USER_IDS", "").split(",")
            if uid.strip()
        }
        if user_id in staff_user_ids:
            return {"statusCode": 200, "body": "ignored_admin"}
        try:
            user_info = slack_client.users_info(user=user_id)
            user_name = user_info.get("user", {}).get("real_name", "")
            if "松尾研" in user_name:
                return {"statusCode": 200, "body": "ignored_admin"}
        except Exception as e:
            log_error(context, action="staff_check_failed", error=e, user_id=user_id)
            emit_metric(context, "StaffCheckError", 1)

    notion = NotionClient(
        cfg.notion_api_key,
        cfg.notion_db_id,
        articles_db_id=cfg.notion_articles_db_id,
        ws_list_db_id=cfg.notion_ws_list_db_id,
    )
    moderate_text = _build_moderation_executor(context, cfg, notion, team_id)

    if inspect_event.kind == "new_message":
        response = handle_new_message(
            context=context,
            cfg=cfg,
            inspect_event=inspect_event,
            slack_client=slack_client,
            notion=notion,
            moderate_text=moderate_text,
        )
    else:
        response = handle_edited_message(
            context=context,
            cfg=cfg,
            inspect_event=inspect_event,
            slack_client=slack_client,
            notion=notion,
            moderate_text=moderate_text,
        )

    write_health(SERVICE, "正常", notion_api_key=cfg.notion_api_key)
    return response


def sqs_worker_handler(event: dict, context: Any) -> dict:
    """SQS ワーカーハンドラ (Partial Batch Failure 対応: 失敗レコードのみ再試行→DLQ退避)."""
    failures: list[dict[str, str]] = []
    for record in event.get("Records") or []:
        msg_id = str(record.get("messageId") or "")
        rec_ctx = build_context(record, context, service=f"{SERVICE}_worker")
        try:
            body_json = json.loads(record.get("body") or "{}")
            _process_slack_event_body(body_json, rec_ctx)
        except Exception as e:
            log_error(rec_ctx, action="sqs_worker_process", error=e, message_id=msg_id)
            emit_metric(rec_ctx, "WorkerError", 1)
            if msg_id:
                failures.append({"itemIdentifier": msg_id})
    return {"batchItemFailures": failures}


def lambda_handler(event: dict, context: Any) -> dict:
    if isinstance(event, dict) and isinstance(event.get("Records"), list):
        return sqs_worker_handler(event, context)

    context = build_context(event, context, service=SERVICE)
    total_timer = Timer()
    log_info(context, action="request_received")

    try:
        raw_headers = event.get("headers") or {}
        lower_headers = {k.lower(): v for k, v in raw_headers.items()}
        if lower_headers.get("x-slack-retry-num"):
            retry_reason = str(lower_headers.get("x-slack-retry-reason") or "").strip().lower()
            # O-4 / ISS-32: http_timeout (初回実行中の可能性高) または理由未指定時のみスキップ。
            # connection_failed / http_error 等の未達エラー再送は破棄せず検査を続行する。
            if not retry_reason or retry_reason == "http_timeout":
                log_info(
                    context,
                    action="retry_skip",
                    retry_num=lower_headers["x-slack-retry-num"],
                    retry_reason=retry_reason or "unspecified",
                )
                return {"statusCode": 200, "body": "ok"}
            log_info(
                context,
                action="retry_accepted",
                retry_num=lower_headers["x-slack-retry-num"],
                retry_reason=retry_reason,
            )

        body = _decode_body(event)
        headers = event.get("headers") or {}
        verifier = SignatureVerifier(load_signing_secret())
        if not verifier.is_valid_request(body, headers):
            log_info(
                context,
                action="verify_signature",
                result="fail",
                detail="invalid signature",
            )
            return {"statusCode": 401, "body": "invalid signature"}

        try:
            body_json = json.loads(body)
        except Exception as e:
            log_error(context, action="parse_json", error=e)
            return {"statusCode": 400, "body": "invalid json"}

        if body_json.get("type") == "url_verification":
            log_info(context, action="url_verification", result="success")
            return {
                "statusCode": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps({"challenge": body_json.get("challenge", "")}),
            }

        # SQS 非同期キューが設定されている場合は署名検証直後に投入し 3 秒以内で 200 ACK を返す (課題5 / ISS-03)
        queue_url = os.getenv("INSPECT_QUEUE_URL", "").strip()
        if queue_url:
            team_id = body_json.get("team_id") or context.slack_team_id
            if not team_id:
                log_info(context, action="missing_team_id", result="fail")
                return {"statusCode": 400, "body": "missing team_id"}
            inspect_event = parse_slack_message_event(body_json, default_team_id=team_id)
            if inspect_event is None:
                return {"statusCode": 200, "body": "ignored"}
            _enqueue_slack_event_to_sqs(queue_url, body_json, inspect_event)
            log_info(context, action="enqueued_to_sqs", team_id=team_id, message_ts=inspect_event.message_ts)
            emit_metric(context, "IngressLatencyMs", total_timer.ms(), unit="Milliseconds")
            return {"statusCode": 200, "body": "enqueued"}

        response = _process_slack_event_body(body_json, context)
        emit_metric(context, "TotalLatencyMs", total_timer.ms(), unit="Milliseconds")
        return response

    except Exception as e:
        log_error(context, action="handler_process", error=e)
        emit_metric(context, "handler_error", 1)
        write_health(SERVICE, "エラー", str(e))
        return {"statusCode": 200, "body": "error_handled"}
