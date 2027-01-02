"""Keep the standalone CLI's CAD imports limited to the formats OptoMech uses."""

import shutil
from pathlib import Path

from desktop.build_portable import narrow_cad

# Locked dependencies of CAD features excluded by narrow_cad, symbolic
# mathematics and interactive completion. Keep the distribution notices.
UNUSED = (
    "ezdxf", "ezdxf.libs", "lib3mf", "py_lib3mf", "sklearn", "scikit_learn.libs",
    "joblib", "threadpoolctl.py", "narwhals", "sympy", "isympy.py", "mpmath",
    "IPython", "ipython_pygments_lexers.py", "jedi", "parso", "matplotlib_inline",
    "pexpect", "ptyprocess", "prompt_toolkit", "stack_data", "executing", "pure_eval",
    "asttokens", "traitlets", "wcwidth", "pygments", "psutil",
    # STEP uses solid colours. Only textured glTF export needs these PNGs.
    "threejs_materials/pbr_properties/_assets",
)


def trim_cad(site: Path) -> None:
    """Run on the private staging directory before bytecode compilation."""
    package = site / "build123d"
    narrow_cad(package)
    # Shape formatting uses a self-contained IPython module. Preserve it and
    # its licence without initializing an interactive shell on each CAD import.
    core = package / "topology/shape_core.py"
    text = core.read_text(encoding="utf-8")
    source = "from IPython.lib.pretty import RepresentationPrinter, pretty"
    if text.count(source) != 1:
        raise RuntimeError("Review build123d's IPython imports before packaging")
    shutil.copyfile(site / "IPython/lib/pretty.py", package / "_ipython_pretty.py")
    replacement = "# Modified by OptoMech to load only the pretty printer.\nfrom build123d._ipython_pretty import RepresentationPrinter, pretty"
    core.write_text(text.replace(source, replacement), encoding="utf-8")
    for name in UNUSED:
        path = site / name
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
