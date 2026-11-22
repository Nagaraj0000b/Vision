import pytest

from src.core.auth_guard import AuthGuard


def test_auth_guard_allows_only_exact_owner_id() -> None:
    guard = AuthGuard(owner_user_id="123456")

    assert guard.is_allowed("123456") is True
    assert guard.is_allowed("654321") is False
    assert guard.is_allowed("") is False
    assert guard.is_allowed(" 123456 ") is False
    assert guard.is_allowed("123456\n") is False


@pytest.mark.parametrize("bad_owner", ["", "   ", " 12345 "])
def test_auth_guard_rejects_invalid_owner_id(bad_owner: str) -> None:
    with pytest.raises(ValueError):
        AuthGuard(owner_user_id=bad_owner)
