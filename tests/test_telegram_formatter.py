from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiogram import Bot
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import EditMessageText, SendMessage

from src.adapters.channels.telegram_adapter import BOT_COMMANDS, TelegramChannelAdapter
from src.adapters.channels.telegram_formatter import (
    format_for_telegram,
    markdown_to_telegram_html,
)
from src.adapters.channels.telegram_html_splitter import (
    TELEGRAM_MAX_MESSAGE_LENGTH,
    split_telegram_html,
)
from src.domain.messages import OutgoingMessage


def test_markdown_to_telegram_html_converts_core_elements() -> None:
    md = (
        "### Daily Summary\n"
        "- **Bold** and __also bold__\n"
        "- *Italic* and _also italic_\n"
        "- Keep snake_case user_id and my_var_name intact\n"
        "- Inline `a < b && c > d` code\n"
        "- Link [Docs](https://example.com/a?x=1&y=\"2\") and [Bad](javascript:alert(1))\n\n"
        "```python\n"
        "def hi(x):\n"
        "    return x < 5 and '**not bold**'\n"
        "```"
    )
    rendered = markdown_to_telegram_html(md)

    assert "<b>Daily Summary</b>" in rendered
    assert "• <b>Bold</b> and <b>also bold</b>" in rendered
    assert "• <i>Italic</i> and <i>also italic</i>" in rendered
    assert "snake_case user_id and my_var_name" in rendered
    assert "<i>" not in rendered.split("snake_case")[1].split("Inline")[0]
    assert "<code>a &lt; b &amp;&amp; c &gt; d</code>" in rendered
    assert '<a href="https://example.com/a?x=1&amp;y=&quot;2&quot;">Docs</a>' in rendered
    assert "javascript:alert(1)" in rendered
    assert '<a href="javascript:' not in rendered
    assert '<pre><code class="language-python">def hi(x):\n' in rendered
    assert "return x &lt; 5 and '**not bold**'</code></pre>" in rendered


def test_markdown_to_telegram_html_escapes_raw_html_and_script_tags() -> None:
    raw = "Watch <script>alert(1)&<></script> and **<tag>&**"
    rendered = markdown_to_telegram_html(raw)
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&amp;&lt;&gt;&lt;/script&gt;" in rendered
    assert "<b>&lt;tag&gt;&amp;</b>" in rendered


def test_split_telegram_html_preserves_tags_and_entities_over_4096() -> None:
    body = "hello &amp; world " * 300
    html_text = f"<b>{body}</b>"
    chunks = split_telegram_html(html_text, limit=TELEGRAM_MAX_MESSAGE_LENGTH)

    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) <= TELEGRAM_MAX_MESSAGE_LENGTH
        assert chunk.startswith("<b>")
        assert chunk.endswith("</b>")
        assert chunk.count("<b>") == chunk.count("</b>")
        assert not chunk.endswith("&amp")
        assert not chunk.endswith("&")


def test_format_for_telegram_handles_long_fenced_code_block() -> None:
    code = "\n".join(f"line_{i} = {i} < 100" for i in range(400))
    chunks = format_for_telegram(f"```python\n{code}\n```", limit=TELEGRAM_MAX_MESSAGE_LENGTH)

    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) <= TELEGRAM_MAX_MESSAGE_LENGTH
        assert chunk.startswith('<pre><code class="language-python">')
        assert chunk.endswith("</code></pre>")


async def test_telegram_adapter_sends_html_and_falls_back_to_plain_on_bad_request() -> None:
    bot = Bot(token="123456:fake-test-token")
    bad_req = TelegramBadRequest(
        method=SendMessage(chat_id=999, text="x"),
        message="Bad Request: can't parse entities",
    )
    send_mock = AsyncMock(side_effect=[bad_req, SimpleNamespace(message_id=701)])
    bot.send_message = send_mock  # type: ignore[method-assign]
    adapter = TelegramChannelAdapter(token="unused", bot=bot)
    try:
        msg_id = await adapter.send_message(
            OutgoingMessage(user_id="100001", chat_id="999", text="**Hello** _world_")
        )
        assert msg_id == "701"
        assert send_mock.await_count == 2
        assert send_mock.await_args_list[0].kwargs["parse_mode"] == ParseMode.HTML
        assert send_mock.await_args_list[0].kwargs["text"] == "<b>Hello</b> <i>world</i>"
        assert "parse_mode" not in send_mock.await_args_list[1].kwargs
        assert send_mock.await_args_list[1].kwargs["text"] == "**Hello** _world_"
    finally:
        await bot.session.close()


async def test_telegram_adapter_edit_message_html_overflow_and_fallback() -> None:
    bot = Bot(token="123456:fake-test-token")
    bad_edit = TelegramBadRequest(
        method=EditMessageText(chat_id=999, message_id=501, text="x"),
        message="Bad Request: can't parse entities",
    )
    edit_mock = AsyncMock(side_effect=[bad_edit, SimpleNamespace(message_id=501)])
    send_mock = AsyncMock(return_value=SimpleNamespace(message_id=502))
    bot.edit_message_text = edit_mock  # type: ignore[method-assign]
    bot.send_message = send_mock  # type: ignore[method-assign]
    adapter = TelegramChannelAdapter(token="unused", bot=bot)
    try:
        long_text = "x" * (TELEGRAM_MAX_MESSAGE_LENGTH + 12)
        ok = await adapter.edit_message("999", "501", long_text)
        assert ok is True
        assert edit_mock.await_count == 2
        assert edit_mock.await_args_list[0].kwargs["parse_mode"] == ParseMode.HTML
        assert "parse_mode" not in edit_mock.await_args_list[1].kwargs
        assert send_mock.await_count == 1
        assert send_mock.await_args_list[0].kwargs["text"] == "x" * 12
    finally:
        await bot.session.close()


def test_bot_commands_include_prefs() -> None:
    names = {cmd.command for cmd in BOT_COMMANDS}
    assert "prefs" in names


def test_formatter_and_splitter_handle_empty_and_invalid_limits() -> None:
    import pytest

    assert markdown_to_telegram_html("") == ""
    assert format_for_telegram("") == []
    assert split_telegram_html("") == []
    assert markdown_to_telegram_html("`**not bold** _not italic_`") == (
        "<code>**not bold** _not italic_</code>"
    )

    with pytest.raises(ValueError, match="positive"):
        format_for_telegram("hi", limit=0)

    with pytest.raises(ValueError, match="positive"):
        split_telegram_html("hi", limit=0)
