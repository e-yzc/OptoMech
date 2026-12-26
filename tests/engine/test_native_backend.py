"""Selection of the optional extension and the Numba reference."""

import pytest

from optomech import _native


def test_reference_bypasses_extension(monkeypatch):
    monkeypatch.setenv("OPTOMECH_BACKEND", "numba")
    monkeypatch.setattr(_native, "_load", lambda: pytest.fail("unexpected extension load"))
    assert _native.backend() is None


def test_optional_extension(monkeypatch):
    monkeypatch.delenv("OPTOMECH_BACKEND", raising=False)
    monkeypatch.setattr(_native, "_load", lambda: None)
    assert _native.backend() is None
    monkeypatch.setenv("OPTOMECH_BACKEND", "cpp")
    with pytest.raises(RuntimeError, match="uv run --with"):
        _native.backend()
    extension = object()
    monkeypatch.setattr(_native, "_load", lambda: extension)
    assert _native.backend() is extension
    monkeypatch.setenv("OPTOMECH_BACKEND", "auto")
    assert _native.backend() is extension
    monkeypatch.setenv("OPTOMECH_BACKEND", "c++")
    with pytest.raises(ValueError, match="OPTOMECH_BACKEND"):
        _native.backend()
