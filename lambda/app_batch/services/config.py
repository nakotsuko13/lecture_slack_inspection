import os
from dataclasses import dataclass
from common.secret_manager import get_secret, get_parameter_by_name
from app_inspect.services.violation_detector import _is_bedrock_model


@dataclass(frozen=True)
class BatchConfig:
    slack_bot_token: str

    openai_api_key: str
    openai_model: str

    notion_api_key: str
    notion_db_id: str
    notion_articles_db_id: str

    use_mock_openai: bool

    max_messages_per_invoke: int
    sleep_ms: int
    detection_mode: str = "auto"


def _get_env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


def load_config(team_id: str) -> BatchConfig:
    prefix = _get_env("SLACK_INSTALLATION_PARAM_PREFIX", default="/slack/installation").rstrip("/")
    slack_bot_token = get_parameter_by_name(f"{prefix}/{team_id}/bot_token")
    if not slack_bot_token:
        raise RuntimeError(f"Missing Slack bot token for team {team_id}.")

    model_name = _get_env("BEDROCK_MODEL_ID") or _get_env("OPENAI_MODEL", default="gpt-4o-mini")
    detection_mode = _get_env("DETECTION_MODE", default="auto").strip().lower() or "auto"
    use_bedrock = detection_mode.startswith("bedrock") or _is_bedrock_model(model_name)

    if use_bedrock:
        try:
            openai_api_key = get_secret("OPENAI_API_KEY_PARAM_NAME")
        except Exception:
            openai_api_key = ""
    else:
        openai_api_key = get_secret("OPENAI_API_KEY_PARAM_NAME")

    return BatchConfig(
        slack_bot_token=slack_bot_token,
        openai_api_key=openai_api_key,
        openai_model=model_name,
        notion_api_key=get_secret("NOTION_API_KEY_PARAM_NAME"),
        notion_db_id=_get_env("NOTION_DB_ID"),
        notion_articles_db_id=_get_env("NOTION_ARTICLES_DB_ID"),
        use_mock_openai=_get_env("USE_MOCK_OPENAI", default="false").lower() == "true",
        max_messages_per_invoke=int(_get_env("BATCH_MAX_MESSAGES_PER_INVOKE", default="2000")),
        sleep_ms=int(_get_env("BATCH_SLEEP_MS", default="100")),
        detection_mode=detection_mode,
    )
