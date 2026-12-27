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


def test_packed_physics_constants_match_reference():
    """Catch stale column indices or status codes even on the pure Python CI job."""
    import re
    from pathlib import Path

    from optomech.engine import kernels

    header = (Path(__file__).parents[2] / "native/physics.h").read_text()
    constants = dict(re.findall(r"inline constexpr (?:I|double) (\w+) = ([^;]+);", header))
    assert {"NF", "NI", "NB", "NORD_MAX", "NTAB_COLS", "CONTINUES", "KIND_REFRACT"} <= constants.keys()
    aliases = {"Pi": "_PI", "TwoPi": "_TWO_PI", "Infinity": "_INF"}
    for name, literal in constants.items():
        key = aliases.get(name, name.replace("KIND_", "_"))
        value = float("inf") if literal == "std::numeric_limits<double>::infinity()" else float(literal)
        assert value == getattr(kernels, key), name
