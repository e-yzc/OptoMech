"""Public imports before any other tests have loaded the engine."""

import subprocess
import sys


def test_lazy_api_is_discoverable_before_the_engine_loads():
    subprocess.run([sys.executable, "-c", """
import sys
from typing import get_type_hints

import optomech

assert set(optomech.__all__) <= set(dir(optomech))
assert {"optomech.cli", "optomech.engine.trace", "optomech.parts.catalog"}.isdisjoint(sys.modules)
from optomech import *
assert all(globals()[name] is getattr(optomech, name) for name in optomech.__all__)
assert get_type_hints(trace_report)["scene"] is Scene
assert get_type_hints(physical_optics)["scene"] is Scene
"""], check=True)
