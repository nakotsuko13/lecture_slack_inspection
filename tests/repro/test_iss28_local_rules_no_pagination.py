"""
ISS-28: ローカルルールの取得がページ送りをせず、1 回の応答の分しか読まない
docs/requirements/issues.md の該当の節: ## 詳細 > ### ISS-28 ローカルルールの取得がページ送りをしない

O-4 修正済み: has_more=True / next_cursor を辿って全ページのローカルルールを取得することを確認。
"""

from unittest.mock import MagicMock
import pytest
from common.notion_client import NotionClient


def test_query_workspace_local_rules_does_not_paginate_even_if_has_more(mocker):
    """O-4 修正後: query_workspace_local_rules は has_more=True のとき next_cursor で次ページまで取得することを確認。"""
    client = NotionClient(
        api_key="secret_test",
        db_id="dummy_db_id",
        articles_db_id="dummy_articles_db_id",
        ws_list_db_id="dummy_ws_list_db_id",
    )

    def _make_item(aid: str, title: str):
        return {
            "properties": {
                "条文ID": {"title": [{"plain_text": aid}]},
                "条項番号": {"rich_text": [{"plain_text": title}]},
                "内容": {"rich_text": [{"plain_text": f"{title}の内容"}]},
                "カテゴリ": {"select": {"name": "独自カテゴリ"}},
                "規約": {"select": {"name": "WS独自規約"}},
            }
        }

    resp1 = MagicMock(ok=True, status_code=200)
    resp1.json.return_value = {
        "results": [_make_item("local-rule-01", "ローカル規則 第1条")],
        "has_more": True,
        "next_cursor": "c1",
    }
    resp2 = MagicMock(ok=True, status_code=200)
    resp2.json.return_value = {
        "results": [_make_item("local-rule-02", "ローカル規則 第2条")],
        "has_more": False,
        "next_cursor": None,
    }
    mock_post = mocker.patch("common.notion_client.requests.post", side_effect=[resp1, resp2])

    rules = client.query_workspace_local_rules("ws-page-1")

    assert mock_post.call_count == 2
    assert mock_post.call_args_list[1].kwargs["json"]["start_cursor"] == "c1"
    assert [r["id"] for r in rules] == ["local-rule-01", "local-rule-02"]
