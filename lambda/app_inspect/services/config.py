import os
from dataclasses import dataclass
from common.secret_manager import get_secret, get_parameter_by_name
from .violation_detector import DEFAULT_WARN_THRESHOLD, _is_bedrock_model


@dataclass(frozen=True)
class InspectConfig:
    slack_bot_token: str
    slack_signing_secret: str
    alert_private_channel_id: str

    openai_api_key: str
    openai_model: str

    notion_api_key: str
    notion_db_id: str
    notion_template_db_id: str
    notion_articles_db_id: str
    notion_ws_list_db_id: str

    min_severity_to_alert: str

    use_mock_openai: bool

    detection_mode: str = "auto"
    bedrock_region: str = "us-east-1"
    warn_threshold: int = DEFAULT_WARN_THRESHOLD
    fail_safe_alert_on_error: bool = True
    local_rules_cache_ttl_seconds: int = 300
    inspect_queue_url: str = ""


def load_signing_secret() -> str:
    return get_secret("SLACK_SIGNING_SECRET_PARAM_NAME")


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def load_config(team_id: str) -> InspectConfig:
    def _get_env(name: str, required: bool = False, default: str = "") -> str:
        v = os.getenv(name, default)
        if required and not v:
            raise RuntimeError(f"Missing env var: {name}")
        return v

    prefix = _get_env("SLACK_INSTALLATION_PARAM_PREFIX", default="/slack/installation").rstrip("/")
    slack_bot_token = get_parameter_by_name(f"{prefix}/{team_id}/bot_token")
    alert_channel_id = get_parameter_by_name(f"{prefix}/{team_id}/alert_channel_id")

    if not slack_bot_token:
        raise RuntimeError(f"Missing Slack bot token for team {team_id}.")

    if not alert_channel_id:
        raise RuntimeError(f"Missing alert channel ID for team {team_id}.")

    model_name = _get_env("BEDROCK_MODEL_ID") or _get_env("OPENAI_MODEL")
    detection_mode = _get_env("DETECTION_MODE", default="auto").strip().lower() or "auto"
    use_bedrock = detection_mode.startswith("bedrock") or _is_bedrock_model(model_name)

    if use_bedrock:
        try:
            openai_api_key = get_secret("OPENAI_API_KEY_PARAM_NAME")
        except Exception:
            openai_api_key = ""
    else:
        openai_api_key = get_secret("OPENAI_API_KEY_PARAM_NAME")

    return InspectConfig(
        slack_bot_token=slack_bot_token,
        slack_signing_secret=load_signing_secret(),
        openai_api_key=openai_api_key,
        notion_api_key=get_secret("NOTION_API_KEY_PARAM_NAME"),
        alert_private_channel_id=alert_channel_id,
        notion_db_id=_get_env("NOTION_DB_ID"),
        notion_template_db_id=_get_env("NOTION_TEMPLATE_DB_ID"),
        notion_articles_db_id=_get_env("NOTION_ARTICLES_DB_ID"),
        notion_ws_list_db_id=_get_env("NOTION_WS_LIST_DB_ID"),
        openai_model=model_name,
        min_severity_to_alert=_get_env("MIN_SEVERITY_TO_ALERT"),
        use_mock_openai=_get_env("USE_MOCK_OPENAI", default="false").lower() == "true",
        detection_mode=detection_mode,
        bedrock_region=_get_env("BEDROCK_REGION") or _get_env("AWS_DEFAULT_REGION", default="us-east-1"),
        warn_threshold=max(0, min(100, _parse_int_env("WARN_THRESHOLD", DEFAULT_WARN_THRESHOLD))),
        fail_safe_alert_on_error=_get_env("FAIL_SAFE_ALERT_ON_ERROR", default="true").lower() != "false",
        local_rules_cache_ttl_seconds=max(0, _parse_int_env("LOCAL_RULES_CACHE_TTL_SECONDS", 300)),
        inspect_queue_url=_get_env("INSPECT_QUEUE_URL"),
    )