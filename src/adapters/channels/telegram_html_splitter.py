import re

TELEGRAM_MAX_MESSAGE_LENGTH = 4096

_TOKEN_RE = re.compile(
    r"(?P<open><(?P<open_name>b|i|code|pre|a)(?:\s[^>]*)?>)"
    r"|(?P<close></(?P<close_name>b|i|code|pre|a)>)"
    r"|(?P<entity>&(?:amp|lt|gt|quot|#\d+|#x[0-9a-fA-F]+);)",
    re.IGNORECASE,
)


def _closing_tags(stack: list[tuple[str, str]]) -> str:
    return "".join(f"</{name}>" for name, _ in reversed(stack))


def _opening_tags(stack: list[tuple[str, str]]) -> str:
    return "".join(raw for _, raw in stack)


def _split_plain_segment(text: str, max_len: int) -> tuple[str, str]:
    """Split plain text cleanly within ``max_len``, preferring newline or space boundaries."""
    if len(text) <= max_len:
        return text, ""
    window = text[:max_len]
    nl_pos = window.rfind("\n")
    if nl_pos > max_len // 2:
        return text[: nl_pos + 1], text[nl_pos + 1 :]
    sp_pos = window.rfind(" ")
    if sp_pos > max_len // 2:
        return text[: sp_pos + 1], text[sp_pos + 1 :]
    return text[:max_len], text[max_len:]


def split_telegram_html(
    html_text: str,
    limit: int = TELEGRAM_MAX_MESSAGE_LENGTH,
) -> list[str]:
    """Split Telegram HTML into <= ``limit`` char chunks without breaking tags or entities."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not html_text:
        return []
    if len(html_text) <= limit:
        return [html_text]

    tokens: list[tuple[str, str, str]] = []
    pos = 0
    for match in _TOKEN_RE.finditer(html_text):
        if match.start() > pos:
            tokens.append(("text", html_text[pos : match.start()], ""))
        if match.group("open") is not None:
            tokens.append(("open", match.group("open"), match.group("open_name").lower()))
        elif match.group("close") is not None:
            tokens.append(("close", match.group("close"), match.group("close_name").lower()))
        else:
            tokens.append(("entity", match.group("entity"), ""))
        pos = match.end()
    if pos < len(html_text):
        tokens.append(("text", html_text[pos:], ""))

    chunks: list[str] = []
    stack: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_len = 0

    def _flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        chunk = "".join(buf) + _closing_tags(stack)
        if chunk:
            chunks.append(chunk)
        reopen = _opening_tags(stack)
        buf = [reopen] if reopen else []
        buf_len = len(reopen)

    for kind, raw, name in tokens:
        if kind == "open":
            extra_close = len(f"</{name}>")
            needed = len(raw) + len(_closing_tags(stack)) + extra_close
            if buf and buf_len + needed > limit:
                _flush()
            stack.append((name, raw))
            buf.append(raw)
            buf_len += len(raw)
        elif kind == "close":
            if stack and stack[-1][0] == name:
                stack.pop()
            else:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx][0] == name:
                        stack.pop(idx)
                        break
            if buf and buf_len + len(raw) + len(_closing_tags(stack)) > limit:
                _flush()
            buf.append(raw)
            buf_len += len(raw)
        elif kind == "entity":
            close_len = len(_closing_tags(stack))
            if buf and buf_len + len(raw) + close_len > limit:
                _flush()
            buf.append(raw)
            buf_len += len(raw)
        else:
            remaining = raw
            while remaining:
                close_len = len(_closing_tags(stack))
                avail = limit - buf_len - close_len
                if avail <= 0:
                    _flush()
                    avail = limit - buf_len - len(_closing_tags(stack))
                    if avail <= 0:
                        avail = max(1, limit - close_len)
                head, remaining = _split_plain_segment(remaining, avail)
                buf.append(head)
                buf_len += len(head)
                if remaining:
                    _flush()

    if buf:
        final_chunk = "".join(buf) + _closing_tags(stack)
        empty_wrapper = _opening_tags(stack) + _closing_tags(stack)
        if final_chunk and (final_chunk != empty_wrapper or not chunks):
            chunks.append(final_chunk)

    return chunks
