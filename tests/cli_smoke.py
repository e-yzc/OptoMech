"""Exercise the extracted CLI archive outside the checkout with no external Python."""

import json
import os
import shutil
import subprocess
import sys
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
    site = runtime / ("Lib" if os.name == "nt" else "lib/python3.12") / "site-packages"
    packages = {path.name.split("-", 1)[0].lower() for path in site.glob("*.dist-info")}
    assert "optomech" in packages and not packages.intersection({"optiland", "vtk", "numba", "llvmlite"})
    for unused in ("threejs_materials/pbr_properties/_assets", "pip", "numpy/tests", "astropy", "sklearn", "sympy"):
        assert not (site / unused).exists(), unused
    # Timestamp-based caches must survive archive creation and extraction.
    for source in (site / "optomech").rglob("*.py"):
        cache = source.parent / "__pycache__" / (source.stem + ".cpython-312.pyc")
        header = cache.read_bytes()[:16]
        if int.from_bytes(header[4:8], "little") == 0:
            assert int.from_bytes(header[8:12], "little") == int(source.stat().st_mtime), source
    runtime.rename(root / "offline")
    for name in ("singlet", "pair"):
        ordered = json.loads(run("sequential", EXAMPLES / f"sequential/{name}.yaml", "--rays", "31",
                                 "--batch-size", "7", "--bench", f"{name}.yaml"))
        assert len(ordered["by_source"]) == 3
    image = json.loads(run("irradiance", scene, "cam_reflected", "--bins", "8", "8", "--batch-size", "17"))
    assert image["binned_power"] > 0
    assert json.loads(run("geometric", EXAMPLES / "clipped_beam.yaml"))["rays_blocked"] == 323
    parts = json.loads(run("parts", "--vendor", "tHoRlAbS"))["parts"]
    assert parts and all(p["vendor"] == "Thorlabs" for p in parts)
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
    run("sequential", EXAMPLES / "sequential/singlet.yaml", "--export-only", "--bench", "lens.yaml")
    ordered = json.loads(run("sequential", EXAMPLES / "sequential/singlet.yaml", "--rays", "200", "--batch-size", "17"))
    assert ordered["by_source"]
    image = json.loads(run("irradiance", "lens.yaml", "image", "--batch-size", "17", "--bins", "8", "8"))
    fixed = json.loads(run("irradiance", EXAMPLES / "sequential/singlet.yaml", "image",
                           "--sequential", "--batch-size", "17", "--bins", "8", "8"))
    assert abs(fixed["binned_power"] - image["binned_power"]) < 1e-12
    summary = json.loads(run("stream", "lens.yaml", "--batch-size", "127", "-o", "hits.jsonl"))
    rows = [json.loads(line) for line in (folder / "hits.jsonl").read_text().splitlines()]
    assert len(rows) == summary["batches"] == 5
    assert [i for row in rows for i in row["detector_hits"]["image"]["ray"]] == list(range(600))
    run("trace", "lens.yaml", "--no-cad")
    run("diffraction", EXAMPLES / "plates/pupil.yaml", "pupil", "--source", "green",
        "--width-mm", "8", "--focal-length-mm", "100", "--slit-mm", "1", "4")
    scan = json.loads(run("fiber-scan", EXAMPLES / "plates/fiber_scan.yaml", "fiber", "--source", "beam_a",
                          "--offsets-mm", "-0.02", "0", "0.02"))
    assert len(scan["samples"]) == 3 and 0 < scan["samples"][1]["coupling"] <= 1
    run("physical", EXAMPLES / "michelson.yaml", "cam", "--source", "HeNe", "--width-mm", "4",
        "--samples", "256")
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "smoke", "version": "1"}}}
    response = subprocess.run([exe, "mcp"], cwd=folder, env=env, timeout=45, check=True,
                              input=(json.dumps(request) + "\n").encode(), stdout=subprocess.PIPE)
    assert "serverInfo" in json.loads(response.stdout)["result"]
    subprocess.run([sys.executable, ROOT / "scripts/check_portable.py", "--cli", exe], check=True, cwd=folder)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="CLI µ ") as tmp:
        check(Path(tmp))
