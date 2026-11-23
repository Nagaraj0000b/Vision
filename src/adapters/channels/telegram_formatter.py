import html
import re

from src.adapters.channels.telegram_html_splitter import (
    TELEGRAM_MAX_MESSAGE_LENGTH,
    split_telegram_html,
)

_FENCED_CODE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\((https?://[^\s)]+)\)")
_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*#*$", re.MULTILINE)
_BULLET_RE = re.compile(r"^([ \t]*)[-*][ \t]+", re.MULTILINE)
_BOLD_STAR_RE = re.compile(r"\*\*(.+?)\*\*")
_BOLD_UNDER_RE = re.compile(r"(?<!\w)__(.+?)__(?!\w)")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)")


def _make_placeholder(index: int) -> str:
    return f"\x00TGPH{index}\x00"


def markdown_to_telegram_html(text: str) -> str:
    """Convert standard Markdown to safe, escaped Telegram HTML."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    placeholders: list[str] = []

    def _stash(html_fragment: str) -> str:
        token = _make_placeholder(len(placeholders))
        placeholders.append(html_fragment)
        return token

    def _replace_fenced(match: re.Match[str]) -> str:
        lang = match.group(1).strip()
        code = html.escape(match.group(2).rstrip("\n"), quote=False)
        if lang:
            safe_lang = html.escape(lang, quote=True)
            return _stash(f'<pre><code class="language-{safe_lang}">{code}</code></pre>')
        return _stash(f"<pre><code>{code}</code></pre>")

    def _replace_inline_code(match: re.Match[str]) -> str:
        code = html.escape(match.group(1), quote=False)
        return _stash(f"<code>{code}</code>")

    def _replace_link(match: re.Match[str]) -> str:
        label = html.escape(match.group(1), quote=False)
        href = html.escape(match.group(2), quote=True)
        return _stash(f'<a href="{href}">{label}</a>')

    working = _FENCED_CODE_RE.sub(_replace_fenced, normalized)
    working = _INLINE_CODE_RE.sub(_replace_inline_code, working)
    working = _LINK_RE.sub(_replace_link, working)

    working = html.escape(working, quote=False)

    working = _HEADING_RE.sub(lambda m: f"<b>{m.group(1)}</b>", working)
    working = _BULLET_RE.sub(r"\1• ", working)
    working = _BOLD_STAR_RE.sub(r"<b>\1</b>", working)
    working = _BOLD_UNDER_RE.sub(r"<b>\1</b>", working)
    working = _ITALIC_STAR_RE.sub(r"<i>\1</i>", working)
    working = _ITALIC_UNDER_RE.sub(r"<i>\1</i>", working)

    for idx in range(len(placeholders) - 1, -1, -1):
        working = working.replace(_make_placeholder(idx), placeholders[idx])

    return working


def format_for_telegram(
    text: str,
    limit: int = TELEGRAM_MAX_MESSAGE_LENGTH,
) -> list[str]:
    """Convert Markdown ``text`` to Telegram HTML and split safely into <= ``limit`` chunks."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not text:
        return []
    rendered = markdown_to_telegram_html(text)
    return split_telegram_html(rendered, limit=limit)
