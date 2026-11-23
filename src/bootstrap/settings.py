from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Secrets(BaseSettings):
    """Runtime secrets loaded from ``.env`` or environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    telegram_bot_token: SecretStr
    owner_telegram_id: str
    gemini_api_key: SecretStr | None = None
    tavily_api_key: SecretStr | None = None

    @field_validator("telegram_bot_token")
    @classmethod
    def _validate_bot_token(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("TELEGRAM_BOT_TOKEN must not be empty")
        return value

    @field_validator("owner_telegram_id")
    @classmethod
    def _validate_owner_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not cleaned.isdigit():
            raise ValueError("OWNER_TELEGRAM_ID must be a numeric Telegram user ID")
        return cleaned

    @field_validator("gemini_api_key", "tavily_api_key", mode="before")
    @classmethod
    def _normalize_optional_key(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def secret_values(self) -> list[str]:
        """Return non-empty raw secret strings for log redaction."""
        values = [self.telegram_bot_token.get_secret_value()]
        if self.gemini_api_key is not None:
            values.append(self.gemini_api_key.get_secret_value())
        if self.tavily_api_key is not None:
            values.append(self.tavily_api_key.get_secret_value())
        return [value for value in values if value]
