"""O-4 (取りこぼし対策・フェイルセーフ強化) の専用ユニットテスト"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from slack_sdk.errors import SlackApiError

from app_batch.services.scanner import iter_channel_messages
from app_inspect.components.slack_event_parser import parse_slack_message_event
from app_inspect.handler import lambda_handler as inspect_lambda_handler
from app_inspect.services.inspection_flow import handle_edited_message
from app_inspect.services.models import InspectEvent, ModerationResult
from app_inspect.services.violation_detector import ViolationDetector
from app_remind.services.reminder import process_rewarn_followup
from common.notion_client import NotionClient
from common.observability import build_context


def _make_rewarned_page(page_id: str = "page-rw-1", hours_ago: int = 50) -> dict:
    sent_at = (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat()
    return {
        "id": page_id,
        "properties": {
            "投稿内容": {"title": [{"plain_text": "外部勧誘リンク投稿"}]},
            "投稿者": {"rich_text": [{"plain_text": "@user1"}]},
            "投稿リンク": {"url": "https://testws.slack.com/archives/C123/p1700000000000100"},
            "再警告送信日時": {"date": {"start": sent_at}},
            "team_id": {"rich_text": [{"plain_text": "T_TEST"}]},
            "通知チャンネルID": {"rich_text": [{"plain_text": "C_ADMIN"}]},
            "通知メッセージTS": {"rich_text": [{"plain_text": "1700000000.999999"}]},
        },
    }


def test_o4_rewarn_followup_escalates_unresolved_post(mocker):
    """再警告から48h以上経過しても投稿が未削除の場合、要エスカレーションへ更新し管理chスレッドへ通知する。"""
    page = _make_rewarned_page("page-rw-01", hours_ago=50)
    mock_notion = MagicMock(spec=NotionClient)
    mock_notion.query_rewarned_records.return_value = [page]
    mock_notion.extract_reminder_fields = NotionClient.extract_reminder_fields
    mock_notion.parse_slack_link = NotionClient.parse_slack_link
    mock_notion.is_past_threshold = NotionClient.is_past_threshold
    mock_notion.mark_escalation_needed.return_value = True

    mock_slack = MagicMock()
    mock_slack.conversations_history.return_value = {
        "messages": [{"ts": "1700000000.000100", "text": "still here"}]
    }
    mocker.patch("app_remind.services.reminder.get_parameter_by_name", return_value="xoxb-test")
    mocker.patch("app_remind.services.reminder.WebClient", return_value=mock_slack)

    stats = process_rewarn_followup(notion=mock_notion, hours_threshold=48)

    assert stats["queried"] == 1
    assert stats["escalated"] == 1
    assert stats["notified_escalation"] == 1
    assert stats["errors"] == 0
    mock_notion.mark_escalation_needed.assert_called_once_with("page-rw-01")
    mock_slack.chat_postMessage.assert_called_once()
    assert "再警告後 48 時間経過" in mock_slack.chat_postMessage.call_args.kwargs["text"]


def test_o4_rewarn_followup_keeps_open_on_slack_api_error(mocker):
    """再警告後フォローアップの存在確認で SlackApiError が起きても誤って対応終了にしない。"""
    page = _make_rewarned_page("page-rw-02", hours_ago=60)
    mock_notion = MagicMock(spec=NotionClient)
    mock_notion.query_rewarned_records.return_value = [page]
    mock_notion.extract_reminder_fields = NotionClient.extract_reminder_fields
    mock_notion.parse_slack_link = NotionClient.parse_slack_link
    mock_notion.is_past_threshold = NotionClient.is_past_threshold

    mock_slack = MagicMock()
    mock_resp = MagicMock()
    mock_resp.data = {"ok": False, "error": "ratelimited"}
    mock_slack.conversations_history.side_effect = SlackApiError("ratelimited", mock_resp)
    mocker.patch("app_remind.services.reminder.get_parameter_by_name", return_value="xoxb-test")
    mocker.patch("app_remind.services.reminder.WebClient", return_value=mock_slack)

    stats = process_rewarn_followup(notion=mock_notion, hours_threshold=48)

    assert stats["errors"] == 1
    assert stats["already_deleted"] == 0
    assert stats["escalated"] == 0
    mock_notion.mark_closed.assert_not_called()
    mock_notion.mark_escalation_needed.assert_not_called()


def test_o4_edit_reopens_closed_violation_and_sends_new_alert():
    """対応終了になった投稿が編集で再び違反となった場合、未対応へ再オープン＋承認ボタン付きアラートを送信する。"""
    slack = MagicMock()
    slack.users_info.return_value = {"user": {"profile": {"display_name": "reoffender"}}}
    slack.conversations_info.return_value = {"channel": {"name": "general"}}
    slack.team_info.return_value = {"team": {"name": "ws1"}}
    slack.chat_postMessage.return_value = {"ok": True, "ts": "1700000100.0001"}

    notion = MagicMock(spec=NotionClient)
    notion.find_violation_by_message_ts.return_value = {
        "id": "page-closed-1",
        "properties": {
            "対応ステータス": {"select": {"name": "対応終了"}},
            "投稿リンク": {"url": "https://ws1.slack.com/archives/C1/p17000000010001"},
        },
    }
    notion.find_article_page_id.return_value = None

    cfg = MagicMock()
    cfg.min_severity_to_alert = "low"
    cfg.fail_safe_alert_on_error = True
    cfg.alert_private_channel_id = "C_ADMIN"
    cfg.notion_api_key = ""
    cfg.notion_template_db_id = ""
    cfg.warn_threshold = 50

    ev = InspectEvent(
        kind="edited_message",
        team_id="T1",
        channel_id="C1",
        user_id="U1",
        message_ts="1700000001.0001",
        text="やっぱりWhatsAppグループ参加して！",
        previous_text="削除済み",
    )
    res = ModerationResult(
        is_violation=True,
        severity="high",
        categories=["宣伝・勧誘"],
        rationale="外部グループ勧誘",
        recommended_reply="",
        confidence=0.95,
        article_id="11-xiii",
        method="Bedrock-v2",
        warning_score=95,
    )

    resp = handle_edited_message(
        context=build_context({}, None, "app_inspect"),
        cfg=cfg,
        inspect_event=ev,
        slack_client=slack,
        notion=notion,
        moderate_text=lambda _t: res,
    )

    assert resp == {"statusCode": 200, "body": "reopened"}
    notion.update_status.assert_called_once_with("page-closed-1", "未対応")
    slack.chat_postMessage.assert_called_once()
    assert "thread_ts" not in slack.chat_postMessage.call_args.kwargs
    notion.update_admin_notification.assert_called_once_with(
        "page-closed-1",
        admin_channel_id="C_ADMIN",
        admin_message_ts="1700000100.0001",
    )


def test_o4_file_share_empty_text_uses_attachment_filename_fallback():
    """file_share で本文が空でも添付ファイル名がある場合は見逃さず検査イベント化する。"""
    body_json = {
        "type": "event_callback",
        "team_id": "T_TEST",
        "event": {
            "type": "message",
            "subtype": "file_share",
            "channel": "C_TEST",
            "user": "U_TEST",
            "text": "",
            "ts": "1700000000.000200",
            "files": [{"title": "確認テスト解答集.pdf", "name": "quiz_answers.pdf"}],
        },
    }
    ev = parse_slack_message_event(body_json)
    assert ev is not None
    assert ev.kind == "new_message"
    assert "確認テスト解答集.pdf" in ev.text


def test_o4_batch_scanner_includes_file_share_and_counts_detection_errors(monkeypatch):
    """app_batch スキャナが file_share を拾い、判定エラー (is_error=True) をサイレントにせず計上する。"""
    client = MagicMock()
    client.conversations_history.return_value = {
        "messages": [
            {"ts": "1.0", "text": "添付ファイル共有", "user": "U1", "subtype": "file_share"},
            {"ts": "2.0", "text": "joined", "subtype": "channel_join"},
        ],
        "has_more": False,
    }
    msgs = list(iter_channel_messages(client, "C1", sleep_ms=0))
    assert [m["ts"] for m in msgs] == ["1.0"]

    with patch("app_batch.handler.load_config") as mock_load, \
         patch("app_batch.handler.WebClient"), \
         patch("app_batch.handler.iter_channel_messages") as mock_iter, \
         patch("app_batch.handler._moderate") as mock_mod:
        cfg = MagicMock()
        cfg.use_mock_openai = False
        cfg.openai_model = "us.amazon.nova-lite-v1:0"
        cfg.detection_mode = "bedrock_v2"
        cfg.max_messages_per_invoke = 10
        cfg.sleep_ms = 0
        cfg.slack_bot_token = "xoxb-test"
        cfg.notion_api_key = "secret"
        cfg.notion_db_id = "db"
        cfg.notion_articles_db_id = ""
        mock_load.return_value = cfg
        mock_iter.return_value = iter([{"ts": "1.0", "text": "test", "user": "U1"}])
        mock_mod.return_value = ModerationResult(
            is_violation=False,
            severity="low",
            categories=[],
            rationale="LLM判定エラー: ThrottlingException",
            recommended_reply="",
            is_error=True,
        )

        from app_batch.handler import lambda_handler as batch_handler
        out = batch_handler(
            {"team_id": "T1", "channel_id": "C1", "dry_run": True},
            SimpleNamespace(aws_request_id="req-1", function_name="batch"),
        )
        assert out["ok"] is True
        assert out["detection_errors"] == 1
        assert out["violations"] == 0


def test_o4_staff_user_ids_env_bypasses_users_info(
    load_contract_fixture, mock_external_services, mock_config, mocker, monkeypatch
):
    """STAFF_USER_IDS 環境変数に登録されたスタッフは users.info に依存せず安全に除外される。"""
    monkeypatch.setenv("STAFF_USER_IDS", "U_STAFF_01,U_STAFF_02")
    mock_external_services["signature"].is_valid_request.return_value = True
    mock_run_mod = mocker.patch("app_inspect.handler.run_moderation")

    event = load_contract_fixture("event_api_message.json")
    body = json.loads(event["body"])
    body["event"]["user"] = "U_STAFF_01"
    event["body"] = json.dumps(body)
    event.setdefault("headers", {}).update({"x-slack-signature": "dummy", "x-slack-request-timestamp": "123"})

    resp = inspect_lambda_handler(event, {})
    assert resp == {"statusCode": 200, "body": "ignored_admin"}
    mock_external_services["slack"].users_info.assert_not_called()
    mock_run_mod.assert_not_called()


def test_o4_bedrock_baseline_error_sets_is_error_true():
    """Bedrock ベースラインモードでも例外時に is_error=True を返却する。"""
    br = MagicMock()
    br.converse.side_effect = RuntimeError("Bedrock service unavailable")
    det = ViolationDetector(
        judge_model="us.amazon.nova-lite-v1:0",
        detection_mode="bedrock",
        bedrock_client=br,
    )
    res = det.detect("テスト投稿")
    assert res.is_violation is False
    assert res.is_error is True
