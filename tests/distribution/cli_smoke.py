"""Exercise the extracted CLI archive outside the checkout with no external Python."""

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"


def check(folder: Path, *, cad: bool = True, native: bool = False, split: bool = False) -> None:
    location = "cli" if native else "cli-cad" if cad else "cli-tools"
    suffix = ".zip" if os.name == "nt" else ".tar.gz" if native else ".tar.xz"
    packages = ROOT / "dist" / (location + "-split" if split else location)
    archive, = packages.glob("OptoMech-CLI-*" + ("-Core" if split else "") + suffix)
    shutil.unpack_archive(archive, folder, **({} if os.name == "nt" else {"filter": "data"}))
    root = folder / "OptoMech"
    assert "Kramer Harrison" in (root / "share/optomech/LICENSE.buchdahl").read_text(encoding="utf8")
    assert (root / "share/optomech/THIRD_PARTY_NOTICES.md").is_file()
    program = "optomech"
    exe = root / "bin" / (program + (".exe" if os.name == "nt" else ""))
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
    if split:
        assert not runtime.exists()
        assert "Optical design" in run("--help").decode()
        assert json.loads(run("trace", scene, "--no-cad"))["rays_launched"] == 300
        services, = packages.glob("OptoMech-CLI-*-Runtime" + suffix)
        shutil.unpack_archive(services, folder, **({} if os.name == "nt" else {"filter": "data"}))
        marker = runtime / "core.id"
        value = marker.read_bytes()
        marker.write_bytes(b"wrong build")
        assert "matching" in json.loads(run("trace", scene, "--no-cad", status=2))["error"]
        marker.write_bytes(value)
    if native:
        assert not runtime.exists()
    else:
        site = runtime / ("Lib" if os.name == "nt" else "lib/python3.12") / "site-packages"
        packages = {path.name.split("-", 1)[0].lower() for path in site.glob("*.dist-info")}
        assert ("build123d" in packages) == cad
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
    bill = json.loads(run("bom", scene))
    assert bill["total_parts"] == 31 and bill["unpriced"] and bill["total_cost_usd"] is None
    assert "active-set" in run("--help").decode()
    fast = json.loads(run("trace", scene))
    assert fast["collisions"] is None and fast["mechanics"]["collision_bodies"]["mode"] == "skipped"
    mounted = json.loads(run("trace", scene, "--collisions"))
    assert fast["detectors"] == mounted["detectors"]
    assert mounted["mechanics"]["assemblies"]["L1"] and mounted["collisions"] == []
    assert mounted["mechanics"]["collision_bodies"]["mode"] == "primitives"
    assert json.loads(run("trace", scene, "--no-cad", "--ghosts", "2"))["ghost_order"] == 2
    fiber = json.loads(run("trace", EXAMPLES / "fiber_to_fiber.yaml", "--no-collisions"))
    assert abs(fiber["detectors"]["fiber_out"]["fiber"]["coupling"] - 0.408359) < 1e-5
    fold = EXAMPLES / "tolerancing/fold.yaml"
    sweep = json.loads(run("tolerance", fold))
    assert sweep["nominal"]["passed"] and sweep["passed"] == 0
    mc = json.loads(run("tolerance", fold, "--monte-carlo", "16", "--seed", "73", "--details"))
    replay = json.loads(run("tolerance", fold, "--replay", "7", "--seed", "73"))
    assert replay["trials"] == [mc["trials"][7]]
    robust = EXAMPLES / "tolerancing/robust.yaml"
    worst = json.loads(run("tolerance", robust, "--worst-case"))
    assert abs(worst["measurements"][0]["value"] - .57) < 1e-12
    design = json.loads(run("tolerance", robust, "--robust-design", "--seed", "73"))
    assert design["selected"]["validation"]["passed"] > design["baseline"]["validation"]["passed"]
    allocation = json.loads(run("tolerance", robust, "--allocate", "--seed", "73"))
    assert allocation["selected"]["training"]["target_met"]
    priced = json.loads(run("tolerance", EXAMPLES / "tolerancing/cost.yaml", "--allocate", "--seed", "73"))
    assert priced["status"] == "enumerated" and priced["evaluations"] == 9
    assert priced["selected"]["validation"]["budget_met"] and priced["selected"]["validation"]["cost"] == 52
    html = folder / "study µ.html"
    assert json.loads(run("tolerance", fold, "--report", html)) == sweep
    saved = html.read_bytes()
    assert b"Sensitivity" in saved and b"fold.tilt_y_deg" in saved
    run("tolerance", fold, "--report", html, status=2)
    assert html.read_bytes() == saved
    run("tolerance", robust, "--allocate", "--report", "study.csv")
    assert "Selected yield" in (folder / "study.csv").read_text(encoding="utf-8")
    recovery = EXAMPLES / "tolerancing/recovery.yaml"
    paired = json.loads(run("tolerance", recovery, "--compensate", "--monte-carlo", "32", "--seed", "73", "--details"))
    assert paired["passed"] < paired["aligned"]["passed"] < 32
    single = json.loads(run("tolerance", recovery, "--compensate", "--replay", "7", "--seed", "73"))
    assert single["trials"] == [paired["trials"][7]]
    doublet = EXAMPLES / "tolerancing/doublet.yaml"
    table = json.loads(run("tolerance", doublet, "--compensate"))
    assert table["kind"] == "sequential-surfaces" and len(table["requirements"]) == 12
    assert table["passed"] < table["aligned"]["passed"]
    witness = json.loads(run("tolerance", doublet, "--worst-case", "--compensate", "--report", "worst.html"))
    limiting = witness["measurements"][witness["limiting_requirement"]]
    assert limiting["wavelength_nm"] in (486.1, 587.6, 656.3) and "field_deg" in limiting
    assert witness["alignment"]["settings"][0]["of"] == "S4"
    assert "adjust_gap_mm" in (folder / "worst.html").read_text(encoding="utf-8")
    prescription = EXAMPLES / "tolerancing/prescription.yaml"
    refocus = json.loads(run("tolerance", prescription, "--compensate"))
    assert refocus["kind"] == "sequential" and refocus["rays_per_trial"] == 1200
    assert refocus["passed"] < refocus["aligned"]["passed"] and not refocus["invalid_geometry"]
    inherited = folder / "inherited.yaml"
    inherited.write_text(prescription.read_text(encoding="utf-8").replace(
        "  fields_deg: [[0, 0], [1, 0]]\n", "") + "\nfields_deg: [[0, 0], [4, 2]]\n", encoding="utf-8")
    coverage = json.loads(run("tolerance", inherited))
    assert coverage["rays_per_trial"] == 1200 and not coverage["nominal"]["passed"]
    fixed_pair = json.loads(run("sequential", prescription))
    assert abs(fixed_pair["by_source"]["source_1"]["rms_radius_mm"] -
               refocus["nominal"]["measurements"][0]["value"]) < 1e-10
    glass = json.loads(run("tolerance", EXAMPLES / "tolerancing/singlet.yaml", "--monte-carlo", "16", "--compensate"))
    assert glass["aligned"]["passed"] > glass["passed"]
    focus = json.loads(run("optimize", EXAMPLES / "worst_field.yaml", "--no-collisions"))
    assert focus["converged"] and focus["feasible"]
    achromat = EXAMPLES / "achromat.yaml"
    reported = json.loads(run("trace", achromat, "--no-collisions", "--rays", "37", "--max-bounces", "5"))
    assert reported["collisions"] is None and reported["detectors"]["focus"]["rays"] == 111
    # The native shortcuts must respect the YAML driver's numeric types.
    for diameter in ("1e1", "1.0e1", "1e+1", "1.0e+1"):
        scene_text = achromat.read_text(encoding="utf-8").replace("diameter: 15", f"diameter: {diameter}")
        (folder / "exponent.yaml").write_text(scene_text, encoding="utf-8")
        status = 0 if diameter == "1.0e+1" else 2
        result = json.loads(run("trace", "exponent.yaml", "--no-collisions", status=status))
        assert ("error" in result) == (status == 2)
    (folder / "focus.yaml").write_text(achromat.read_text(encoding="utf-8") + """
optimize:
  variables: [{of: focus, vary: x, min: 148, max: 152}, {of: doublet, vary: x, range: 1}]
  objective: {at: focus, measure: rms_radius_mm, group_by: source, aggregation: mean}
  constraints:
    - {at: focus, measure: coverage, min: 1}
    - {at: focus, measure: rms_radius_mm, source: blue, max: 0.1}  # 100 µm
""", encoding="utf-8")
    fitted = json.loads(run("optimize", "focus.yaml", "--max-iterations", "60", "--no-cad", "-o", "solved µ.yaml"))
    assert fitted["converged"] and fitted["feasible"] and fitted["objective"] < fitted["initial_objective"]
    assert len(fitted["variables"]) == 2 and len(fitted["constraints"]) == 2
    assert "# 100 µm" in (folder / fitted["solved_scene"]).read_text(encoding="utf-8")
    linked = (folder / "focus.yaml").read_text(encoding="utf-8").replace(
        "{of: focus, vary: x, min: 148, max: 152}, {of: doublet, vary: x, range: 1}",
        "{of: [doublet, focus], vary: y, range: 0.01}, {of: focus, vary: along_axis, range: 2}")
    (folder / "linked.yaml").write_text(linked, encoding="utf-8")
    translated = json.loads(run("optimize", "linked.yaml", "--no-cad", "--max-iterations", "2"))
    assert translated["variables"][0]["of"] == ["doublet", "focus"]
    assert translated["variables"][1]["vary"] == "along_axis"
    audit = json.loads(run("audit-dimensions", "la1509-a", "BA1S/M", "la1509-a"))
    assert [r["part_number"] for r in audit["parts"]] == ["LA1509-A", "BA1S/M"]
    assert sum(audit["summary"].values()) == 2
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
    for name in ("singlet", "pair"):
        ordered = json.loads(run("sequential", EXAMPLES / f"sequential/{name}.yaml", "--rays", "31",
                                 "--batch-size", "7", "--bench", f"{name}.yaml"))
        assert len(ordered["by_source"]) == 3
    design = json.loads(run("sequential", EXAMPLES / "sequential/pair.yaml", "--optimize", "pair-solved.yaml",
                            "--imaging", "--samples", "64", "--defocus-mm", "-0.05", "0.05"))
    assert design["optimization"]["merit"] < design["optimization"]["initial_merit"]
    assert len(design["imaging"]["through_focus"]) == 2 and design["imaging"]["mtf"][0] == 1
    warm = json.loads(run("sequential", EXAMPLES / "sequential/pair.yaml", "--optimize", "warm.yaml",
                          "--rays", "512", "--draft-rays", "64"))["optimization"]
    assert warm["draft"]["used"] and warm["draft"]["candidate_merit"] < warm["draft"]["original_merit"]
    assert warm["converged"]
    run("sequential", EXAMPLES / "sequential/pair.yaml", "--optimize", "grid.yaml",
        "--trace-field-deg", "0", "0", "--trace-field-deg", "-1", "2")
    grid = json.loads(run("sequential", "grid.yaml"))
    assert [row["field_deg"] for row in grid["fields"]] == [[0, 0], [-1, 2]]
    run("sequential", EXAMPLES / "thermal/barrel.yaml", "--optimize", "barrel-solved.yaml",
        "--rays", "64", "--trace-field-deg", "0", "0", "--trace-field-deg", "1", "0")
    barrel = json.loads((folder / "barrel-solved.yaml").read_text(encoding="utf-8"))
    assert barrel["fields_deg"] == [[0, 0], [1, 0]]
    assert barrel["tolerancing"]["errors"] and barrel["thermal"]["cases"] and barrel["barrel"]["spacers"]
    combined = folder / "combined.yaml"
    combined.write_text(prescription.read_text(encoding="utf-8") + """
optimize:
  variables:
    - {of: rear, vary: gap_after, bounds: [40, 48]}
""", encoding="utf-8")
    solve = ("sequential", combined, "--optimize", "with-study.yaml", "--rays", "64")
    assert "tolerancing study" in json.loads(run(*solve, status=2))["error"]
    assert not (folder / "with-study.yaml").exists()
    chosen = json.loads(run("sequential", "pair-solved.yaml", "--geometry-only"))
    assert chosen["geometry_only"] and chosen["image_gap_mm"] == design["image_gap_mm"]
    image = json.loads(run("irradiance", scene, "cam_reflected", "--bins", "8", "8", "--batch-size", "17"))
    assert image["binned_power"] > 0
    assert json.loads(run("detectors", EXAMPLES / "clipped_beam.yaml"))["rays_blocked"] == 323
    parts = json.loads(run("parts", "--vendor", "tHoRlAbS"))["parts"]
    assert parts and all(p["vendor"] == "Thorlabs" for p in parts)
    (folder / "physical.yaml").write_text("""sources:
  - {name: beam, type: gaussian, position: [0,0,0], axis: [1,0,0], waist_diameter: 0.4, wavelength_nm: 633}
elements:
  - {name: L, type: ideal_lens, position: [20,0,0], axis: [1,0,0], focal_length: 100, diameter: 2}
  - {name: D, type: detector, position: [120,0,0], axis: [1,0,0], diameter: 4}
""", encoding="utf-8")
    focus = json.loads(run("physical", "physical.yaml", "D", "--source", "beam", "--width-mm", "2", "--samples", "128"))
    assert abs(focus["power"]-1) < 1e-10 and abs(focus["d4sigma_mm"][0]-.2014906141) < 1e-8
    relay = json.loads(run("physical", EXAMPLES / "fiber_to_fiber.yaml", "fiber_out",
                           "--source", "fiber_in", "--samples", "256"))
    assert relay["model"] == "surface" and abs(relay["coupling"] - 0.40861280066) < 1e-6
    if native:
        refined = json.loads(run("physical", EXAMPLES / "fiber_to_fiber.yaml", "fiber_out",
                                 "--source", "fiber_in", "--samples", "128", "--max-samples", "256",
                                 "--tolerance", "1e-12"))
        assert refined["convergence"]["samples"] == [128, 256]
        assert not refined["convergence"]["converged"] and "coupling" not in refined
        for name in ("fiber_to_fiber", "michelson", "fiber_confocal_draft"):
            extra = ["--installed"] if name == "fiber_to_fiber" else []
            solution = json.loads(run("optimize", EXAMPLES / f"{name}.yaml", "--no-cad", *extra))
            assert solution["converged"] and solution["all_targets_met"], solution
        # The desktop editor has a separate smoke test. Check this transport
        # with no runtime and include the wave launch minimum in its preview.
        process = subprocess.Popen([exe, "view", scene, "--no-open"], cwd=folder, env=env,
                                   stdout=subprocess.PIPE, text=True)
        try:
            base = process.stdout.readline().strip()
            assert base.startswith("http://127.0.0.1:")
            for asset in ("inspect.js", "lighting.js", "studio.js", "studio.css", "three.module.min.js", "OrbitControls.js"):
                with urlopen(base + asset, timeout=10) as response:
                    assert response.headers.get_content_type() == ("text/css" if asset.endswith(".css") else "text/javascript")
                    assert response.read(), asset
            headers = {"Origin": base.rsplit("/", 2)[0], "X-OptoMech": "inspect"}
            for command in ("preview", "evaluate"):
                req = Request(base + command, data=(EXAMPLES / "fiber_to_fiber.yaml").read_bytes(), headers=headers)
                with urlopen(req, timeout=60) as response:
                    packet = response.read()
                n, = struct.unpack_from("<I", packet)
                metadata = json.loads(packet[4:4+n])
                assert len(packet) > n+4 and (len(packet)-n-4) % 32 == 0
                if command == "preview":
                    assert metadata["report"] is None
                else:
                    assert metadata["report"]["detectors"] == fiber["detectors"]
        finally:
            process.terminate()
            process.wait(timeout=10)
        return
    assert "error" in json.loads(run("trace", scene, "--cad", status=2))
    (root / "offline").rename(runtime)
    loss = run("sequential", prescription, "--optimize", "lost.yaml", "--focus-gap-mm", "39", "45",
               "--aiming", "iterative", "--rays", "32", status=2)
    assert "tolerancing" in json.loads(loss)["error"] and not (folder / "lost.yaml").exists()
    conflict = run("sequential", EXAMPLES / "sequential/pair.yaml", "--optimize", "conflict.yaml",
                   "--focus-gap-mm", "39", "45", "--rays", "32", status=2)
    assert "optimize plan" in json.loads(conflict)["error"] and not (folder / "conflict.yaml").exists()
    run(*solve)
    assert "tolerancing:" in (folder / "with-study.yaml").read_text(encoding="utf-8")
    assert json.loads(run("tolerance", "with-study.yaml"))["kind"] == "sequential"
    env["OPTOMECH_REQUIRE_NATIVE"] = "1"
    assert json.loads(run("trace", EXAMPLES / "michelson.yaml", "--no-cad"))["detectors"]["cam"]
    assert "native execution required" in json.loads(run("trace", scene, "--png", "plot.png", status=2))["error"]
    del env["OPTOMECH_REQUIRE_NATIVE"]
    assert "error" in json.loads(run("trace", "missing.yaml", status=2))
    report = json.loads(run("trace", scene, "--cad" if cad else "--collisions", "--ghosts", "2", "--png", "plot.png"))
    assert "mechanics" in report and "diagnostics" in report and "collisions" in report
    assert (folder / "plot.png").read_bytes().startswith(b"\x89PNG")
    if cad:
        run("step", scene, "--no-vendor", "--no-holes", "-o", "assembly.step")
        assert (folder / "assembly.step").stat().st_size > 0
    else:
        assert report["mechanics"]["collision_bodies"]["mode"] == "primitives"
        assert "error" in json.loads(run("step", scene, "-o", "assembly.step", status=2))
    run("optimize", EXAMPLES / "worst_field.yaml", "-o", "solved.yaml")
    run("trace", "solved.yaml", "--no-cad")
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
    options = [] if cad else ["--without-cad"]
    subprocess.run([sys.executable, ROOT / "scripts/packaging/desktop/check_portable.py", "--cli", *options, exe], check=True, cwd=folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--with-tools", "--without-cad", action="store_true",
                      help="include the editor, MCP, plotting and diffraction tools")
    mode.add_argument("--with-cad", action="store_true", help="include all tools, solid checks and STEP export")
    mode.add_argument("--native-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--split-runtime", action="store_true", help="separate the selected add-ons from the CLI")
    args = parser.parse_args()
    basic = not (args.with_tools or args.with_cad)
    if basic and args.split_runtime:
        parser.error("--split-runtime requires --with-tools or --with-cad")
    with tempfile.TemporaryDirectory(prefix="CLI µ ") as tmp:
        check(Path(tmp), cad=args.with_cad, native=basic, split=args.split_runtime)
