"""
ISS-32: Slack の送り直しを、理由（x-slack-retry-reason）を見ずにすべて捨てる
docs/requirements/issues.md の該当の節: ## 詳細 > ### ISS-32 送り直しを理由を見ずに捨てる

O-4 修正済み: http_timeout のみスキップし、connection_failed / http_error 等の未達エラー再送は
署名検証・判定処理を実行して見逃しを防ぐことを確認。
"""

import copy
import pytest
from app_inspect.handler import lambda_handler


@pytest.mark.parametrize("retry_reason", ["http_timeout", "connection_failed", "http_error"])
def test_retry_discarded_regardless_of_reason(
    retry_reason, load_contract_fixture, mock_external_services, mock_config, mocker
):
    """O-4 修正後: http_timeout はスキップ、connection_failed / http_error は署名検証・判定を実行する。"""
    mock_external_services["signature"].is_valid_request.return_value = True
    safe_result = mocker.MagicMock(is_violation=False, severity="low", is_error=False)
    mock_run_moderation = mocker.patch("app_inspect.handler.run_moderation", return_value=safe_result)

    event = copy.deepcopy(load_contract_fixture("event_api_message.json"))
    event["headers"] = {
        "content-type": "application/json",
        "x-slack-retry-num": "1",
        "x-slack-retry-reason": retry_reason,
    }

    resp = lambda_handler(event, {})

    assert resp["statusCode"] == 200
    assert resp["body"] == "ok"
    if retry_reason == "http_timeout":
        mock_external_services["signature"].is_valid_request.assert_not_called()
        mock_run_moderation.assert_not_called()
    else:
        mock_external_services["signature"].is_valid_request.assert_called_once()
        mock_run_moderation.assert_called_once()
