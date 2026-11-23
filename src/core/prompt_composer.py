import logging
from collections.abc import Sequence
from datetime import UTC, datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.domain.memory import MemoryFact
from src.domain.persona import AgentPersona, UserPreferences, UserPreferencesUpdate
from src.interfaces.persona import IPersonaLoader, IUserPrefsStore

logger = logging.getLogger(__name__)

_PREFS_USAGE = (
    "Usage:\n"
    "• `/prefs` — view your current preferences\n"
    "• `/prefs name <value>` (or `preferred_name`, use `none` to clear)\n"
    "• `/prefs tone <value>` (e.g. concise, casual, formal)\n"
    "• `/prefs language <value>` (e.g. English, Hinglish)\n"
    "• `/prefs timezone <IANA>` (e.g. Asia/Kolkata, America/New_York)\n"
    "• `/prefs currency <CODE>` (e.g. INR, USD, EUR)\n"
    "• `/prefs reset` — restore defaults"
)
_PREFS_UNAVAILABLE = "⚙️ User preferences are currently unavailable."
_VALID_PREF_KEYS = frozenset({"name", "preferred_name", "tone", "language", "timezone", "currency"})


def _format_local_datetime(now: datetime, tz_name: str) -> str:
    """Format ``now`` in ``tz_name`` (falling back safely to UTC if unavailable)."""
    utc_now = now.astimezone(UTC) if now.tzinfo is not None else now.replace(tzinfo=UTC)
    resolved_tz = tz_name
    tz: tzinfo
    try:
        tz = ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        tz = UTC
        resolved_tz = "UTC"
    local_dt = utc_now.astimezone(tz)
    offset = local_dt.strftime("%z")
    offset_fmt = f"UTC{offset[:3]}:{offset[3:]}" if len(offset) == 5 else "UTC"
    tz_abbr = local_dt.tzname() or resolved_tz
    return (
        f"Current local date and time: "
        f"{local_dt.strftime('%A, %Y-%m-%d %H:%M')} {tz_abbr} ({resolved_tz}, {offset_fmt})"
    )


def _format_prefs_block(prefs: UserPreferences) -> str:
    """Render ``UserPreferences`` as a compact system-prompt section."""
    lines = ["User preferences (follow these naturally):"]
    if prefs.preferred_name:
        lines.append(f"- Preferred name: {prefs.preferred_name}")
    lines.append(f"- Tone: {prefs.tone}")
    lines.append(f"- Language: {prefs.language}")
    lines.append(f"- Timezone: {prefs.timezone}")
    lines.append(f"- Currency: {prefs.currency}")
    return "\n".join(lines)


def _format_prefs_reply(prefs: UserPreferences) -> str:
    """Render ``UserPreferences`` for the Telegram ``/prefs`` command."""
    name_display = prefs.preferred_name or "(not set)"
    return (
        "⚙️ **Your Preferences**\n"
        f"• **Name:** {name_display}\n"
        f"• **Tone:** {prefs.tone}\n"
        f"• **Language:** {prefs.language}\n"
        f"• **Timezone:** `{prefs.timezone}`\n"
        f"• **Currency:** `{prefs.currency}`\n\n"
        f"{_PREFS_USAGE}"
    )


def _build_prefs_update(key: str, raw_value: str) -> UserPreferencesUpdate:
    """Convert a ``/prefs <key> <value>`` pair into a validated ``UserPreferencesUpdate``."""
    if key in {"name", "preferred_name"}:
        if raw_value.strip().lower() in {"none", "clear", "-"}:
            return UserPreferencesUpdate(clear_preferred_name=True)
        return UserPreferencesUpdate(preferred_name=raw_value)
    if key == "tone":
        return UserPreferencesUpdate(tone=raw_value)
    if key == "language":
        return UserPreferencesUpdate(language=raw_value)
    if key == "timezone":
        return UserPreferencesUpdate(timezone=raw_value)
    return UserPreferencesUpdate(currency=raw_value)


class PromptComposer:
    """Composes Vision's final system prompt from persona, time, prefs, facts, and summary."""

    def __init__(
        self,
        persona_loader: IPersonaLoader | None = None,
        prefs_store: IUserPrefsStore | None = None,
    ) -> None:
        """Initialize the composer with optional persona loader and user preferences store."""
        self._persona_loader = persona_loader
        self._prefs_store = prefs_store

    @staticmethod
    def compose(
        persona: AgentPersona | None = None,
        prefs: UserPreferences | None = None,
        summary: str | None = None,
        facts: Sequence[MemoryFact] = (),
        now: datetime | None = None,
    ) -> str | None:
        """Merge persona documents, local date/time, user prefs, facts, and rolling summary."""
        sections: list[str] = []
        if persona is not None:
            sections.extend((persona.soul, persona.identity, persona.brain))

        if persona is not None or prefs is not None:
            tz_name = prefs.timezone if prefs is not None else "UTC"
            sections.append(_format_local_datetime(now or datetime.now(UTC), tz_name))

        if prefs is not None:
            sections.append(_format_prefs_block(prefs))

        if facts:
            fact_lines = [f"- [{fact.category}] {fact.content}" for fact in facts]
            sections.append("Known long-term facts about this user:\n" + "\n".join(fact_lines))

        if summary:
            sections.append(f"Summary of the earlier conversation with this user:\n{summary}")

        return "\n\n".join(sections) if sections else None

    async def compose_for_turn(
        self,
        user_id: str,
        summary: str | None = None,
        facts: Sequence[MemoryFact] = (),
        now: datetime | None = None,
    ) -> str | None:
        """Load persona and ``user_id``'s preferences, then compose the turn's system prompt."""
        persona: AgentPersona | None = None
        if self._persona_loader is not None:
            try:
                persona = self._persona_loader.load()
            except Exception:
                logger.warning("Failed to load persona documents", exc_info=True)

        prefs: UserPreferences | None = None
        if self._prefs_store is not None:
            try:
                prefs = await self._prefs_store.get_prefs(user_id)
            except Exception:
                logger.warning("Failed to load prefs for user_id=%s", user_id, exc_info=True)
                prefs = UserPreferences(user_id=user_id)

        return self.compose(
            persona=persona,
            prefs=prefs,
            summary=summary,
            facts=facts,
            now=now,
        )

    async def handle_prefs_command(self, user_id: str, arg: str) -> str:
        """Handle ``/prefs``, ``/prefs <key> <value>``, and ``/prefs reset`` for ``user_id``."""
        if self._prefs_store is None:
            return _PREFS_UNAVAILABLE

        cleaned = arg.strip()
        if not cleaned:
            prefs = await self._prefs_store.get_prefs(user_id)
            return _format_prefs_reply(prefs)

        if cleaned.lower() == "reset":
            await self._prefs_store.reset_prefs(user_id)
            return "♻️ Your preferences have been reset to defaults."

        parts = cleaned.split(maxsplit=1)
        key = parts[0].lower()
        if key not in _VALID_PREF_KEYS or len(parts) < 2 or not parts[1].strip():
            return f"ℹ️ Invalid preference command.\n\n{_PREFS_USAGE}"

        try:
            update = _build_prefs_update(key, parts[1])
        except ValueError as exc:
            detail = str(exc).splitlines()[0]
            return f"⚠️ Invalid value for `{key}`: {detail}"

        updated = await self._prefs_store.update_prefs(user_id, update)
        return f"✅ Updated `{key}`.\n\n{_format_prefs_reply(updated)}"
