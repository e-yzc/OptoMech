# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Build one OptoMech distribution, or explicitly select all seven."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Each child owns its dependencies. In particular, running the basic CLI builder
# must not first sync the desktop project's development environment.
DESKTOP = ("--locked", "--with", "pyinstaller==6.22.3", "scripts/packaging/desktop/build_portable.py")
CLI = ("scripts/packaging/cli/build_cli.py",)
LEAN = ("--isolated", "--no-dev")
TARGETS = {
    "desktop": ("Desktop with CAD", DESKTOP),
    "desktop-lite": ("Desktop without CAD", (*LEAN, *DESKTOP, "--without-cad")),
    "html": ("Offline browser workspace", (*LEAN, "--locked", "scripts/packaging/web/build.py")),
    "html-lite": ("Offline optical inspector", ("scripts/packaging/web/build_inspector.py",)),
    "cli": ("Standalone optical CLI", CLI),
    "cli-tools": ("CLI with editor, MCP and diffraction", (*CLI, "--with-tools")),
    "cli-cad": ("CLI with tools and CAD", (*CLI, "--with-cad")),
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, prog="uv run build_dist.py", formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(f"  {name:14} {description}" for name, (description, _) in TARGETS.items())
        + "\n\nNative packages target this computer. Activate Emscripten for HTML builds. Outputs go to dist/.",
    )
    parser.add_argument("target", choices=[*TARGETS, "all"])
    parser.add_argument("--dry-run", action="store_true", help="show the selected build commands without running them")
    args = parser.parse_args(argv)
    selected = tuple(TARGETS) if args.target == "all" else (args.target,)
    # A script environment set up by uv is not the project's environment.
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    if not args.dry_run and "html-lite" in selected and not shutil.which("emcmake"):
        parser.error("activate the Emscripten SDK first (emcmake is missing from PATH)")
    for name in selected:
        command = ["uv", "run", *TARGETS[name][1]]
        print(f"[{name}] {' '.join(command)}", flush=True)
        if args.dry_run:
            continue
        result = subprocess.run(command, cwd=ROOT, env=env)
        if result.returncode:
            print(f"Build failed for {name}.", file=sys.stderr)
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
