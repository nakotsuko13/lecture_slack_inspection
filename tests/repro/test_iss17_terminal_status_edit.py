"""
ISS-17: 状態の流れに抜けがある（未対応の放置、再警告済みのその後、対応終了の投稿が再び違反になったとき）
docs/requirements/issues.md の該当の節: ## 詳細 > ### ISS-17 状態の流れの抜け

O-4 修正済み: 対応終了・対応不要の投稿が編集後に再び違反となった場合は reopen_violation を返し、
新規アラート通知および未対応への再オープンを行う（未対応は既存スレッドへの追記継続）。
"""

import pytest
from app_inspect.services.models import ModerationResult
from app_inspect.services.violation_transition import decide_edit_transition


@pytest.mark.parametrize(
    "status,expected_action",
    [
        ("対応終了", "reopen_violation"),
        ("対応不要", "reopen_violation"),
        ("未対応", "reply_still_violation"),
    ],
)
def test_edit_transition_with_terminal_or_unhandled_status_returns_reply_still_violation(status, expected_action):
    """O-4 修正後: 対応終了・対応不要の投稿が編集後も違反なら reopen_violation、未対応なら reply_still_violation を返すことを確認。"""
    existing_page = {
        "id": "page-test-123",
        "properties": {
            "対応ステータス": {"select": {"name": status}},
        },
    }
    result = ModerationResult(
        is_violation=True,
        severity="high",
        categories=["迷惑行為"],
        rationale="編集後も依然として規約違反の内容が含まれています",
        recommended_reply="削除を推奨します",
        confidence=0.9,
        article_id="edu-3-ii",
        method="LLM",
    )

    decision = decide_edit_transition(
        existing_page=existing_page,
        result=result,
        min_severity_to_alert="medium",
    )

    assert decision.action == expected_action
    assert decision.current_status == status
