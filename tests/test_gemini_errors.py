from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from src.adapters.brains.gemini_adapter import GeminiBrainAdapter, translate_genai_error
from src.domain.errors import PermanentBrainError, TransientBrainError
from src.domain.memory import ChatMessage

_T0 = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
_FAKE_SECRET = "AIzaFakeSecretKey1234567890abcdefghijk"


class _RaisingModels:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    async def generate_content(self, **_kwargs: object) -> object:
        raise self._exc


class _RaisingClient:
    def __init__(self, exc: Exception) -> None:
        self.aio = SimpleNamespace(models=_RaisingModels(exc))


@pytest.mark.parametrize("code", [500, 503, 504])
def test_server_errors_map_to_transient_without_secret_leak(code: int) -> None:
    exc = genai_errors.ServerError(
        code=code,
        response_json={"error": {"message": f"upstream failed key={_FAKE_SECRET}"}},
    )
    translated = translate_genai_error(exc)

    assert isinstance(translated, TransientBrainError)
    assert translated.status_code == code
    assert translated.reason == f"gemini:{code}"
    assert _FAKE_SECRET not in str(translated)
    assert _FAKE_SECRET not in translated.reason


@pytest.mark.parametrize("code", [408, 429])
def test_rate_limit_and_request_timeout_client_errors_map_to_transient(code: int) -> None:
    exc = genai_errors.ClientError(
        code=code,
        response_json={"error": {"message": f"quota hit key={_FAKE_SECRET}"}},
    )
    translated = translate_genai_error(exc)

    assert isinstance(translated, TransientBrainError)
    assert translated.status_code == code
    assert translated.reason == f"gemini:{code}"
    assert _FAKE_SECRET not in str(translated)


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_client_auth_and_bad_request_errors_map_to_permanent(code: int) -> None:
    exc = genai_errors.ClientError(
        code=code,
        response_json={"error": {"message": f"invalid key={_FAKE_SECRET}"}},
    )
    translated = translate_genai_error(exc)

    assert isinstance(translated, PermanentBrainError)
    assert translated.status_code == code
    assert translated.reason == f"gemini:{code}"
    assert _FAKE_SECRET not in str(translated)


def test_network_and_timeout_errors_map_to_transient() -> None:
    for exc in (TimeoutError("timed out"), ConnectionResetError("reset")):
        translated = translate_genai_error(exc)
        assert isinstance(translated, TransientBrainError)
        assert translated.reason.startswith("gemini:network:")

    try:
        import httpx2
    except ImportError:
        return
    transport_exc = httpx2.ConnectError(f"cannot reach host key={_FAKE_SECRET}")
    translated = translate_genai_error(transport_exc)
    assert isinstance(translated, TransientBrainError)
    assert _FAKE_SECRET not in translated.reason


async def test_gemini_adapter_generate_raises_translated_domain_errors() -> None:
    msg = (ChatMessage(role="user", content="hello", created_at=_T0),)

    transient_client = _RaisingClient(genai_errors.ServerError(code=503, response_json={}))
    adapter_t = GeminiBrainAdapter(client=transient_client, model_id="gemini-3.5-flash-lite")
    with pytest.raises(TransientBrainError) as exc_info:
        await adapter_t.generate(user_id="100001", messages=msg)
    assert exc_info.value.status_code == 503

    perm_client = _RaisingClient(genai_errors.ClientError(code=403, response_json={}))
    adapter_p = GeminiBrainAdapter(client=perm_client, model_id="gemini-3.5-flash-lite")
    with pytest.raises(PermanentBrainError) as perm_info:
        await adapter_p.generate(user_id="100001", messages=msg)
    assert perm_info.value.status_code == 403


def test_unknown_and_base_api_errors_translate_safely() -> None:
    unknown = translate_genai_error(RuntimeError(f"bad state {_FAKE_SECRET}"))
    assert isinstance(unknown, PermanentBrainError)
    assert unknown.reason == "gemini:error:RuntimeError"
    assert _FAKE_SECRET not in str(unknown)

    api_502 = translate_genai_error(genai_errors.APIError(code=502, response_json={}))
    assert isinstance(api_502, TransientBrainError)
    assert api_502.status_code == 502

    api_418 = translate_genai_error(genai_errors.APIError(code=418, response_json={}))
    assert isinstance(api_418, PermanentBrainError)
    assert api_418.status_code == 418
