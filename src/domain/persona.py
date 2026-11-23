from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_PREFERRED_NAME_LEN = 50
MAX_TONE_LEN = 40
MAX_LANGUAGE_LEN = 40
MAX_CURRENCY_LEN = 10


def _validate_single_line(value: str, field_name: str, max_length: int) -> str:
    """Validate non-empty single-line preference text within ``max_length``."""
    if "\n" in value or "\r" in value:
        raise ValueError(f"{field_name} must not contain newlines")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank")
    if len(cleaned) > max_length:
        raise ValueError(f"{field_name} must be at most {max_length} characters")
    return cleaned


def _validate_timezone(value: str) -> str:
    """Validate an IANA timezone name via ``zoneinfo.ZoneInfo``."""
    cleaned = _validate_single_line(value, "timezone", 64)
    try:
        ZoneInfo(cleaned)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown IANA timezone: {cleaned!r}") from exc
    return cleaned


class AgentPersona(BaseModel):
    """Modular persona sections loaded from ``persona/SOUL.md``, ``IDENTITY.md``, ``BRAIN.md``."""

    model_config = ConfigDict(frozen=True)

    soul: str = Field(min_length=1)
    identity: str = Field(min_length=1)
    brain: str = Field(min_length=1)

    @field_validator("soul", "identity", "brain")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("persona section must not be blank")
        return cleaned


class UserPreferences(BaseModel):
    """Per-user persona and formatting preferences scoped strictly by ``user_id``."""

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1)
    preferred_name: str | None = None
    tone: str = "concise"
    language: str = "English"
    timezone: str = "Asia/Kolkata"
    currency: str = "INR"

    @field_validator("user_id")
    @classmethod
    def _validate_user_id(cls, value: str) -> str:
        return _validate_single_line(value, "user_id", 128)

    @field_validator("preferred_name")
    @classmethod
    def _validate_preferred_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\n" in value or "\r" in value:
            raise ValueError("preferred_name must not contain newlines")
        cleaned = value.strip()
        if not cleaned:
            return None
        if len(cleaned) > MAX_PREFERRED_NAME_LEN:
            raise ValueError(f"preferred_name must be at most {MAX_PREFERRED_NAME_LEN} characters")
        return cleaned

    @field_validator("tone")
    @classmethod
    def _validate_tone(cls, value: str) -> str:
        return _validate_single_line(value, "tone", MAX_TONE_LEN)

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str) -> str:
        return _validate_single_line(value, "language", MAX_LANGUAGE_LEN)

    @field_validator("timezone")
    @classmethod
    def _validate_tz(cls, value: str) -> str:
        return _validate_timezone(value)

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str) -> str:
        return _validate_single_line(value, "currency", MAX_CURRENCY_LEN).upper()


class UserPreferencesUpdate(BaseModel):
    """Typed partial update DTO for ``IUserPrefsStore.update_prefs``."""

    model_config = ConfigDict(frozen=True)

    preferred_name: str | None = None
    clear_preferred_name: bool = False
    tone: str | None = None
    language: str | None = None
    timezone: str | None = None
    currency: str | None = None

    @field_validator("preferred_name")
    @classmethod
    def _validate_preferred_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_single_line(value, "preferred_name", MAX_PREFERRED_NAME_LEN)

    @field_validator("tone")
    @classmethod
    def _validate_tone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_single_line(value, "tone", MAX_TONE_LEN)

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_single_line(value, "language", MAX_LANGUAGE_LEN)

    @field_validator("timezone")
    @classmethod
    def _validate_tz(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_timezone(value)

    @field_validator("currency")
    @classmethod
    def _validate_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_single_line(value, "currency", MAX_CURRENCY_LEN).upper()
