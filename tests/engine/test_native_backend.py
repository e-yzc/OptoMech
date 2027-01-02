"""Thread limits and the packed table layout passed to the native extension."""

import pytest

from optomech import _native


def test_worker_limit(monkeypatch):
    monkeypatch.setattr(_native.os, "cpu_count", lambda: 4)
    monkeypatch.delenv("OPTOMECH_NUM_THREADS", raising=False)
    assert _native.workers() == 4
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "2")
    assert _native.workers() == 2
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "8")
    assert _native.workers() == 4
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "0")
    with pytest.raises(RuntimeError, match="OPTOMECH_NUM_THREADS"):
        _native.workers()


def test_packed_physics_constants_match_reference():
    """Catch stale column indices or status codes between Python and C++."""
    import re
    from pathlib import Path

    from optomech.engine import kernels

    header = (Path(__file__).parents[2] / "native/core/physics.h").read_text()
    constants = dict(re.findall(r"inline constexpr (?:I|double) (\w+) = ([^;]+);", header))
    assert {"NF", "NI", "NB", "NORD_MAX", "NTAB_COLS", "CONTINUES", "KIND_REFRACT"} <= constants.keys()
    aliases = {"Pi": "_PI", "TwoPi": "_TWO_PI", "Infinity": "_INF"}
    for name, literal in constants.items():
        key = aliases.get(name, name.replace("KIND_", "_"))
        value = float("inf") if literal == "std::numeric_limits<double>::infinity()" else float(literal)
        assert value == getattr(kernels, key), name
