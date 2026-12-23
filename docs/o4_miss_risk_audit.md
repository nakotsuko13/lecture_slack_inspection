# O-4: 取りこぼし（見逃し）リスク全件コード監査・フェイルセーフ対策レポート

本ドキュメントは、任意要件 **O-4（判定できなかったときの扱い＋システムのコードから見逃しの可能性を列挙）** に基づき、`lambda/` 配下の全 6 Lambda（`app_inspect`, `app_alert`, `app_remind`, `app_batch`, `app_oauth`, `app_admin`）および `common/` を横断監査した結果をまとめたものです。

---

## 1. コードから抽出した「見逃し（取りこぼし）」リスク全 15 件

| ID | 発生フェーズ | 該当箇所 | 見逃しが起きる原因 | 深刻度 | 対応状況 |
|---|---|---|---|---|---|
| **MISS-01** (ISS-01) | LLM 違反判定 | `app_inspect/services/violation_detector.py`, `moderation.py`, `inspection_flow.py`, `handler.py`, `app_batch/handler.py` | API タイムアウト・スロットリング・JSON パース失敗等の例外が `is_violation=False` として握り潰され、ログ・メトリクスも出ず「安全」と誤認される | **最高** | **実装済み**（全モード `is_error=True` 統一＋構造化エラーログ＋`DetectionError` メトリクス＋管理chへ「⚠️ 自動判定エラー（要目視確認）」通知＋`app_batch` の `detection_errors` 計上） |
| **MISS-02** (ISS-03) | イベント受付 | `app_inspect/handler.py`, `infra/stacks/infra_stack.py` | 同期処理が Slack Events API の 3 秒制限を超過すると Slack が失敗とみなし再送、さらに再送が破棄されて投稿が欠落 | **最高** | **実装済み**（`INSPECT_QUEUE_URL` による SQS 即時投入 `<100ms` ACK＋DLQ＋CloudWatch アラーム） |
| **MISS-03** (ISS-32) | リトライ制御 | `app_inspect/handler.py` (`lambda_handler`) | `x-slack-retry-num` があると `x-slack-retry-reason` を見ずに一律 `200 ok` で破棄するため、`connection_failed` / `http_error`（初回未達）の投稿が永久に欠落 | **高** | **実装済み**（`http_timeout` または理由未指定時のみスキップし、`connection_failed` / `http_error` 等の未達エラー再送は署名検証・判定を実行） |
| **MISS-04** (ISS-08) | イベント解析 | `app_inspect/components/slack_event_parser.py`, `app_batch/services/scanner.py` | `subtype` 付きの投稿を一律スキップしていたため、ファイル添付（`file_share`：解答 PDF 共有や勧誘画像付き投稿）・スレッド全体公開（`thread_broadcast`）・`/me` 投稿（`me_message`）が全件見逃される | **高** | **実装済み**（3 種の `subtype` を検査対象に追加＋`file_share` で本文空でも添付ファイル名 `[添付ファイル: ...]` を検査用テキストに補完） |
| **MISS-05** (ISS-09) | スタッフ除外 | `app_inspect/handler.py` (`_process_slack_event_body`) | スタッフ判定の `slack_client.users_info()` がレート制限等で例外を投げると `error_handled` で終了し一般投稿まで未判定になる。また `real_name` に「松尾研」を含めるだけで回避可能 | **高** | **実装済み**（`users_info` を `try/except` 保護し失敗時は監視続行するフェイルセーフ化＋改ざん不可能な `STAFF_USER_IDS` 環境変数に対応） |
| **MISS-06** (ISS-04) | 削除検知・リマインド | `app_remind/services/reminder.py` (`check_message_exists`) | `conversations_history` が `SlackApiError`（`ratelimited` / `not_in_channel` 等）を投げると `False`（削除済み）を返し、**未削除の違反投稿を勝手に「対応終了」に閉じてしまう** | **最高** | **実装済み**（戻り値を `Optional[bool]` に変更し API エラー時は `None` を返却。`None` 時は絶対に `mark_closed` せず `errors` 計上して次回再確認） |
| **MISS-07** (O-4 補足) | 再警告後の追跡 | `app_remind/services/reminder.py`, `app_remind/handler.py`, `common/notion_client.py` | `process_reminders()` は `警告済み` のみ監視しており、**`再警告済み` になった後に投稿が削除・改善されないまま放置されてもエスカレーション通知が一切行われない** | **高** | **実装済み**（`query_rewarned_records()` / `mark_escalation_needed()` / `process_rewarn_followup()` を実装し、再警告から 48h 経過後も未削除なら管理chスレッドへ「🚨 要エスカレーション」通知） |
| **MISS-08** (ISS-17) | 編集後ライフサイクル | `app_inspect/services/violation_transition.py`, `inspection_flow.py` | 「対応終了」「対応不要」になった投稿をユーザーが後から違反文に編集し直しても、過去の閉じたスレッドへの小さな返信のみで承認ボタンも出ず見逃される | **高** | **実装済み**（`reopen_violation` 遷移を追加し、Notion を `未対応` へ再オープン＋承認/不要ボタン付き新規アラートを管理chへ送信） |
| **MISS-09** (ISS-28) | ルール読込 | `common/notion_client.py` (`query_workspace_local_rules`) | Notion DB クエリが `has_more` / `next_cursor` のページネーション未対応のため、101 件目以降の WS ローカルルールが黙って適用されない | **中** | **実装済み**（カーソル循環防止付きのページネーションループへ修正） |
| **MISS-10** (ISS-07) | 過去一括スキャン | `lambda/app_batch/services/config.py`, `infra/stacks/infra_stack.py` | `app_batch` が既定で旧モデル（`gpt-4o-mini` / `llm_score`）のまま残り、Bedrock 移行後に過去スキャンだけ旧方式／エラー全件見逃しになる | **中** | **実装済み**（CDK から `BEDROCK_MODEL_ID` / `DETECTION_MODE` を供給し、`app_batch` 側で Bedrock 優先切替＋`detection_errors` 集計に対応） |
| **MISS-11** (ISS-11) | ワークスペース導入 | `app_oauth/handler.py`, `app_inspect/services/config.py` | OAuth インストール時に `alert_channel_id` が未指定だと `load_config()` が毎回 `RuntimeError` を投げ、その WS 全員の投稿が永続的に未監視となる | **高** | 残存リスク（OAuth 画面での通知先 ch 必須バリデーション＋未設定時のヘルスアラート通知を推奨） |
| **MISS-12** (ISS-12) | 違反ログ記録 | `app_inspect/services/inspection_flow.py`, `app_alert/services/actions.py` | `create_violation_log()` 失敗時に `notion_page_id=None` のまま進み、48 時間リマインドおよび編集監視から脱落する | **中** | 残存リスク（SQS ワーカー経由での再試行連携・Notion 書込リトライおよびアラート文面への手動登録喚起を推奨） |
| **MISS-13** (ISS-13) | 重複判定 | `common/notion_client.py` (`check_duplicate_violation`) | 重複チェックのフィルタが `Message_TS` 単体のため、異なるチャンネル／WS で同一タイムスタンプが偶然一致すると別投稿が重複スキップされる | **中** | 残存リスク（`team_id`＋`チャンネル`＋`Message_TS` の複合フィルタ化を推奨） |
| **MISS-14** (ISS-27) | レガシーデータ追跡 | `app_remind/services/reminder.py` (`_resolve_slack_client`) | `team_id` が空の過去レコードがクライアント未解決として毎回スキップされ続け、管理者に気づかれない | **低** | 残存リスク（`skipped_no_client > 0` 時の CloudWatch メトリクス／ヘルス警告通知を推奨） |
| **MISS-15** | マルチモーダル投稿 | `slack_event_parser.py`, `violation_detector.py` | テキストが空で画像（勧誘 QR コード・講義スクショ）や PDF 本文のみに違反がある投稿はテキスト検査だけでは検知不能 | **中** | 一部緩和（`file_share` のファイル名抽出まで実装済み。将来拡張として Amazon Nova Lite のマルチモーダル画像入力対応を推奨） |

---

## 2. フェイルセーフ動作の検証（自動テスト）

今回の O-4 実装により、以下すべての異常系・抜け道経路をユニットテストおよび再現テストで検証済みです（**全 207 件 PASS**）：

- **判定エラー時のフェイルセーフ（ISS-01）**:
  - `tests/repro/test_iss01_detection_failure_is_non_violation.py`: `llm_score` / `luna` / `decisions` / `run_moderation` すべてで `is_error=True`・`log_error`・`DetectionError` メトリクス記録を検証。
  - `tests/unit/test_v2_and_resilience.py::test_inspection_flow_fail_safe_notifies_on_detection_error`: `is_error=True` 時に管理チャンネルへ「⚠️ 自動判定エラー（要目視確認）」が通知されることを検証。
  - `tests/unit/test_o4_fail_safe.py::test_o4_bedrock_baseline_error_sets_is_error_true` / `test_o4_batch_scanner_includes_file_share_and_counts_detection_errors`: Bedrock ベースラインおよび `app_batch` でも判定エラーを黙殺しないことを検証。
- **存在確認エラー時の誤クローズ防止（ISS-04）**:
  - `tests/repro/test_iss04_existence_check_error_treated_as_deleted.py`: `ratelimited` 等で `check_message_exists` が `None` を返し、`mark_closed` が呼ばれないことを検証。
- **再警告後の未改善エスカレーション（O-4 補足）**:
  - `tests/unit/test_o4_fail_safe.py::test_o4_rewarn_followup_escalates_unresolved_post` / `test_o4_rewarn_followup_keeps_open_on_slack_api_error`: 48h 経過後も未削除の `再警告済み` レコードが `要エスカレーション` に更新され管理chスレッドに通知されることを検証。
- **イベント取りこぼし防止（ISS-08 / ISS-09 / ISS-17 / ISS-28 / ISS-32）**:
  - `tests/repro/test_iss08_subtype_messages_ignored.py` / `test_iss09_staff_exclusion_by_real_name.py` / `test_iss17_terminal_status_edit.py` / `test_iss28_local_rules_no_pagination.py` / `test_iss32_retry_discarded_regardless_of_reason.py` および `tests/unit/test_o4_fail_safe.py` にて全件検証。
