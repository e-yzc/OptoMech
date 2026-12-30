"""Exercise the extracted CLI archive outside the checkout with no external Python."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def check(folder: Path) -> None:
    archive, = (ROOT / "dist/cli").glob("OptoMech-CLI-*")
    shutil.unpack_archive(archive, folder, **({} if os.name == "nt" else {"filter": "data"}))
    root = folder / "OptoMech"
    exe = root / "bin" / ("optomech.exe" if os.name == "nt" else "optomech")
    env = dict(os.environ, PATH="", PYTHONHOME=str(folder), PYTHONPATH=str(folder),
               OPTOMECH_CACHE=str(folder / "cache"), MPLBACKEND="Agg")
    (folder / "optomech.py").write_text("raise ImportError('outside runtime')", encoding="utf-8")

    def run(*args, status=0):
        proc = subprocess.run([exe, *args], cwd=folder, capture_output=True, env=env, timeout=180)
        assert proc.returncode == status, (args, proc.returncode, proc.stdout[-500:], proc.stderr[-2000:])
        return proc.stdout

    scene = "beam µ.yaml"
    shutil.copy(EXAMPLES / "beam_expander.yaml", folder / scene)
    runtime = root / "runtime"
    runtime.rename(root / "offline")
    assert json.loads(run("geometric", EXAMPLES / "clipped_beam.yaml"))["rays_blocked"] == 323
    assert "error" in json.loads(run("trace", scene, status=2))
    (root / "offline").rename(runtime)
    assert "error" in json.loads(run("trace", "missing.yaml", status=2))
    report = json.loads(run("trace", scene, "--ghosts", "2", "--png", "plot.png"))
    assert "mechanics" in report and "diagnostics" in report and "collisions" in report
    assert (folder / "plot.png").read_bytes().startswith(b"\x89PNG")
    run("step", scene, "--no-vendor", "--no-holes", "-o", "assembly.step")
    assert (folder / "assembly.step").stat().st_size > 0
    run("optimize", EXAMPLES / "worst_field.yaml", "-o", "solved.yaml")
    run("trace", "solved.yaml", "--no-cad")
    run("sequential", EXAMPLES / "sequential/singlet.yaml", "--bench", "lens.yaml")
    run("diffraction", EXAMPLES / "plates/pupil.yaml", "pupil", "--source", "green",
        "--width-mm", "8", "--focal-length-mm", "100", "--slit-mm", "1", "4")
    run("physical", EXAMPLES / "michelson.yaml", "cam", "--source", "HeNe", "--width-mm", "4",
        "--samples", "256")
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "1"}}}
    response = subprocess.run([exe, "mcp"], cwd=folder, env=env, timeout=45, check=True,
                              input=(json.dumps(request) + "\n").encode(), stdout=subprocess.PIPE)
    assert "serverInfo" in json.loads(response.stdout)["result"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="CLI µ ") as tmp:
        check(Path(tmp))
