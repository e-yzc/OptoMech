"""Command line entry point. Output is JSON on stdout; errors are JSON with exit code 2."""

from __future__ import annotations

import argparse
import errno
import json
import sys
from pathlib import Path

from .analysis.convergence import READINGS
from .analysis.field_quality import FIELD_QUALITIES
from .analysis.report import collision_mode
from .cli_analysis import (
    _cmd_beam,
    _cmd_converge,
    _cmd_convert,
    _cmd_diffraction,
    _cmd_extinction,
    _cmd_fiber_scan,
    _cmd_irradiance,
    _cmd_optimize,
    _cmd_physical,
    _cmd_sequential,
    _cmd_stream,
    _cmd_thermal,
    _cmd_tolerance,
    _cmd_trace,
    _load_scene,
)
from .cli_parts import (
    _cmd_audit,
    _cmd_bom,
    _cmd_catalog,
    _cmd_dimensions,
    _cmd_fetch,
    _cmd_generic,
    _cmd_lens_audit,
    _cmd_lens_import,
    _cmd_lens_library,
    _cmd_mcp,
    _cmd_mounts,
    _cmd_parts,
    _cmd_step,
)
from .parts import catalog
from .scene import CAD_MISSING, CAD_MODULES, SceneError

_VENDOR_BODIES = ("check collisions against vendor STEP bodies (requires CAD and all bodies cached). "
                  "Otherwise use catalog solids with CAD, approximate boxes and cylinders without it")
_DEVICE = ("auto or cpu: the compiled kernels, float64, the one engine. The GPU engines are frozen: gpu, mps or cuda "
           "trace on the cpu all the same, and the report's diagnostics say so")


_ALLOW_LARGE = ("trace even where the rays would take more memory than a trace takes without asking (about 4 GB, "
                "estimated from the ray counts); without it such a scene is refused and nothing is traced")


def _collision_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--vendor-bodies", action="store_true", help=_VENDOR_BODIES)
    group.add_argument("--cad", dest="collision_mode", action="store_const", const="cad",
                       help="Check solid models with the CAD tools.")
    group.add_argument("--collisions", "--no-cad", dest="collision_mode", action="store_const", const="primitives",
                       help="Check final collisions with approximate boxes and cylinders.")
    group.add_argument("--no-collisions", dest="collision_mode", action="store_const", const="skipped",
                       help="Skip the final collision check. Hardware still blocks rays.")
    parser.set_defaults(collision_mode="skipped")


def _workspace_port(args, folder: Path) -> int | None:
    """Return the port to bind, or None if we reopened a compatible workspace."""
    import urllib.request
    import webbrowser

    from .view import field_query
    from .view.workspace import BUILD_ID

    if not args.port or args.no_browser:
        return args.port
    address = f"http://localhost:{args.port}"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with client.open(address + "/api/workspace", timeout=1) as response:
            config = json.loads(response.read(8192))
    except (OSError, ValueError):
        return args.port
    # Leave old sessions and their unsaved edits intact during app upgrades.
    if (getattr(sys, "frozen", False) and args.port == 8765 and isinstance(config, dict)
            and "optomech" in config and config.get("build") != BUILD_ID):
        return 0
    if config != {"optomech": str(folder.expanduser().resolve()), "device": args.device,
                  "rays": args.rays, "allow_large": args.allow_large, "build": BUILD_ID}:
        return args.port
    address += field_query(args.field_quality)
    print(f"OptoMech workspace: {address}", file=sys.stderr)
    webbrowser.open(address)
    return None


def _cmd_view(args) -> None:
    if (sys.platform == "darwin" and getattr(sys, "frozen", False)
            and sys.argv[1:] in ([], ["--no-browser"], ["--browser"])):
        from .view.macos import instance
        from .view.workspace import BUILD_ID

        edition = "optics" if BUILD_ID.endswith("-optics") else "full"
        path = Path.home() / ".optomech" / f"{edition}.port"
        with instance(path, native=not args.browser, silent=args.no_browser) as publish:
            if publish is not None:
                _start_view(args, publish)
        return
    _start_view(args)


def _start_view(args, publish=None) -> None:
    from .view.reload import source_checkout
    from .view.server import serve

    if args.workspace and (args.scene or args.session):
        raise SceneError("Choose a workspace folder, a scene file or a recording.")
    folder = None
    port = args.port
    if args.session:
        from .view.recording import RecordingError, Session

        if args.scene:
            raise SceneError("give a scene file or --session DIR")
        try:
            Session(args.session)  # fail early with a clear message if the folder holds no session
        except RecordingError as e:
            raise SceneError(str(e)) from None
    elif not args.scene:
        from .view.workspace import default_workspace

        folder = args.workspace or default_workspace()
        port = args.port if publish else _workspace_port(args, folder)
        if port is None:
            return
    else:
        _load_scene(args.scene, args.rays, args.allow_large)  # fail early with a clear message if the file is broken
    try:
        serve(args.scene, port=port, rays=args.rays, device=args.device, session=args.session,
              allow_large=args.allow_large, workspace=folder, open_browser=folder is not None and not args.no_browser,
              desktop=bool(getattr(sys, "frozen", False) and folder and not (args.browser or args.no_browser)),
              watch=args.standalone and source_checkout(), on_port=publish, field_quality=args.field_quality)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            if publish and args.port:
                # Another edition or an older app may still own the default port.
                args.port = 0
                return _start_view(args, publish)
            raise SceneError(f"Port {args.port} is in use. Use --port 0 to select a free port.") from None
        raise SceneError(f"Cannot open the viewer: {exc}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="optomech", description="Optical bench layout and ray tracing.")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, handler, *, help):
        options = sub.add_parser(name, help=help)
        options.set_defaults(func=handler)
        return options

    sub.add_parser("detectors", help="detector readings with optional individual hits",
                               add_help=False)
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] in ("detectors", "geometric"):
        from .geometric import main as geometric_main

        return geometric_main(arguments[1:])

    command("thermal", _cmd_thermal, help="trace declared thermal cases").add_argument("scene")
    tol = command("tolerance", _cmd_tolerance, help="study placement and manufacturing errors on benches and prescriptions")
    tol.add_argument("scene")
    method = tol.add_mutually_exclusive_group()
    method.add_argument("--sensitivity", action="store_true", help="probe each error in both directions (default)")
    method.add_argument("--monte-carlo", type=int, metavar="N")
    method.add_argument("--replay", type=int, metavar="INDEX")
    for flag, action in (("--worst-case", "worst_case"), ("--robust-design", "robust_design"), ("--allocate", "allocate")):
        method.add_argument(flag, dest="search", action="store_const", const=action)
    tol.add_argument("--seed", type=int, default=0)
    tol.add_argument("--compensate", action="store_true", help="use declared adjusters or sequential refocus")
    tol.add_argument("--report", type=Path, help="write a new .html or .csv tolerance report")
    tol.add_argument("--details", action="store_true", help="include each Monte Carlo trial")

    conv = command("sequential-convert", _cmd_convert, help="convert a sequential system between YAML, ZMX, SEQ and Optiland JSON")
    conv.add_argument("source")
    conv.add_argument("-o", "--output", required=True)
    conv.add_argument("--native", action="store_true", help="require air-spaced singlet YAML for bench export")
    conv.add_argument("--strict", action="store_true", help="fail on conversion warnings")
    conv.add_argument("--aiming", choices=("paraxial", "iterative"), help="set the imported aiming mode")

    seq = command("sequential", _cmd_sequential, help="trace, optimize or image a lens prescription")
    seq.add_argument("scene")
    seq.add_argument("--rays", type=int, default=200, help="rays per wavelength (200)")
    seq.add_argument("--batch-size", type=int, default=65536, help="maximum rays per batch (65536)")
    seq.add_argument("--strategy", choices=("active-set", "trust-region", "projected", "classic", "v"),
                     metavar="{active-set,trust-region,projected}", help="solver for --optimize (default active-set)")
    seq.add_argument("--draft-rays", type=int, help="optimize a smaller pupil sample to seed the full solve")
    seq.add_argument("--optimize", metavar="OUTPUT.yaml", help="optimize and write a new prescription")
    seq.add_argument("--focus-gap-mm", type=float, nargs=2, metavar=("LO", "HI"),
                     help="with --optimize, solve for the signed image gap within these bounds")
    seq.add_argument("--configurations", metavar="CASES.yaml", help="trace named surface overrides")
    seq.add_argument("--aiming", choices=("paraxial", "iterative"),
                     help="override pupil aiming, iterative targets the physical stop")
    for command_parser in (seq, conv):
        command_parser.add_argument("--material", action="append", metavar="NAME=MODEL",
                                    help="select a local dispersion model for an Optiland JSON name (repeatable)")
    seq.add_argument("--imaging", action="store_true", help="compute the diffraction PSF and MTF")
    seq.add_argument("--samples", type=int, default=128, help="pupil samples per side for imaging")
    seq.add_argument("--geometry-only", action="store_true",
                     help="Use equal ray weights and skip power and optical path for fixed geometric traces")
    seq.add_argument("--trace-field-deg", type=float, nargs=2, action="append", metavar=("X", "Y"),
                     help="trace and optimize this geometric field in degrees (repeat for multiple fields)")
    seq.add_argument("--field-deg", type=float, nargs=2, metavar=("X", "Y"),
                     help="image a field tilted toward local x and y in degrees")
    seq.add_argument("--defocus-mm", type=float, nargs="+", help="image plane offsets in mm")
    seq.add_argument("--weights", type=float, nargs="+", help="relative incident powers in wavelength order")
    seq.add_argument("--png", help="write the PSF image to a new PNG")
    seq.add_argument("--bench", metavar="OUTPUT.yaml", help="write a new native bench scene")
    seq.add_argument("--export-only", action="store_true", help="convert without tracing, requires --bench")

    stream = command("stream", _cmd_stream, help="write batches of geometric detector hits to a new JSON Lines file")
    stream.add_argument("scene")
    stream.add_argument("-o", "--output", required=True)
    stream.add_argument("--rays", type=int, help="override the ray count of every source")
    stream.add_argument("--batch-size", type=int, default=16384, help="launch rays per batch (16384)")
    stream.add_argument("--max-rays", type=int, default=5_000_000, help="whole-scene active rays per bounce (5000000)")
    stream.add_argument("--ghosts", type=int, help="maximum Fresnel reflections")
    stream.add_argument("--no-blocking", action="store_true", help="let rays pass through hardware")
    stream.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)

    t = command("trace", _cmd_trace, help="trace a scene file and print a JSON report")
    t.add_argument("scene")
    quality_help = ("full fits beam sizes, waist and M² (default). Fast defers these measurements. "
                    "Progressive sends a fast JSON preview to stderr before the full report on stdout.")
    t.add_argument("--field-quality", choices=FIELD_QUALITIES, default="full", help=quality_help)
    t.add_argument("--device", default="auto", help=_DEVICE)
    t.add_argument("--dtype", choices=["float32", "float64"], default=None,
                   help="float64 is the one float type; float32 traces in float64 and the diagnostics say so")
    t.add_argument("--rays", type=int, default=None, help="override the ray count of every source")
    t.add_argument("--power-balance", action="store_true", help="account for terminal, lost and pruned ray power")
    t.add_argument("--max-bounces", type=int, default=64)
    t.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)
    t.add_argument("--png", default=None, help="also write a top/side view image to this path")
    t.add_argument("--irradiance", nargs=2, metavar=("DETECTOR", "PNG"),
                   help="write a geometric irradiance image at a detector with pixel_um")
    t.add_argument("--no-blocking", action="store_true", help="let rays pass through mounts, posts and other hardware")
    _collision_options(t)
    t.add_argument("--ghosts", type=int, default=None,
                   help="trace ghost rays up to this many Fresnel reflections (0 disables). "
                        "Defaults to the scene's fresnel.ghost_order or 0.")
    t.add_argument("--min-child-power", type=float, default=None,
                   help="a split's reflected light, a ghost or a second diffraction order is traced only where it "
                        "carries more than this share of its parent ray's power; default: the scene's "
                        "children.min_power, else 0 (only rays of no power are dropped)")

    c = command("converge", _cmd_converge, help="check detector sampling by doubling rays per source")
    c.add_argument("scene")
    c.add_argument("detector")
    c.add_argument("measure", choices=READINGS, help="coupling always uses the field model")
    c.add_argument("--rays", type=int, default=500, help="initial samples per source (500)")
    c.add_argument("--max-rays", type=int, default=32000, help="last samples per source (32000)")
    c.add_argument("--atol", type=float, default=0.001, help="absolute span of three readings (0.001)")
    c.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)

    er = command("extinction", _cmd_extinction, help="compare orthogonal analyzer settings before and after SMF coupling")
    er.add_argument("scene")
    er.add_argument("detector")
    er.add_argument("--source", required=True)
    er.add_argument("--analyzer", required=True, help="linear polarizer in the return arm")
    er.add_argument("--monitor", required=True, help="collimated pupil after the analyzer, facing the fibre")
    er.add_argument("--width-mm", required=True, type=float, help="side of the pupil integration square")
    er.add_argument("--samples", type=int, default=128, help="grid samples per axis")
    er.add_argument("--rays", type=int)
    er.add_argument("--refine", action="store_true", help="check 1x, 2x, 4x rays and double the grid at 4x")
    er.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)

    scan = command("fiber-scan", _cmd_fiber_scan, help="experimental axial overlap scan of a centred round lens")
    scan.add_argument("scene")
    scan.add_argument("detector")
    scan.add_argument("--source", required=True)
    scan.add_argument("--rays", type=int)
    scan.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)
    scan.add_argument("--offsets-mm", type=float, nargs="+", default=[0.], help="axial fibre displacements")

    physical = command("physical", _cmd_physical, help="propagate and combine scalar fields at a detector or fibre")
    physical.add_argument("scene")
    physical.add_argument("detector", help="name of the detector or monitor at the end of the path")
    physical.add_argument("--source", required=True, help="name of the Gaussian or collimated source")
    physical.add_argument("--solver", choices=["auto", "angular_spectrum", "scaled", "surface", "mesh"], default="auto")
    physical.add_argument("--width-mm", type=float, help="side of the input or pupil window in mm")
    physical.add_argument("--plane-width-mm", action="append", default=[], metavar="ELEMENT=WIDTH",
                          help="set the scaled field window at an intermediate element, repeat for other planes")
    physical.add_argument("--output-width-mm", type=float, help="independent detector window for scaled, surface or mesh")
    physical.add_argument("--samples", type=int, default=512, help="samples per side before padding (512)")
    physical.add_argument("--tolerance", type=float, help="refine sampling until successive measurements agree to this relative tolerance")
    physical.add_argument("--max-samples", type=int, help="limit adaptive refinement to this many samples per side")
    physical.add_argument("--padding", type=int, default=2, help="FFT grid side as a multiple of samples (2)")
    physical.add_argument("--png", help="also draw the detector irradiance in a new PNG")
    physical.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)

    dif = command("diffraction", _cmd_diffraction, help="propagate a forward scalar pupil to a virtual HCIPy observation plane")
    dif.add_argument("scene")
    dif.add_argument("detector", help="a wide monitor or detector before the aperture")
    dif.add_argument("--source", required=True)
    dif.add_argument("--width-mm", required=True, type=float, help="side of the square sampled pupil")
    plane = dif.add_mutually_exclusive_group(required=True)
    plane.add_argument("--focal-length-mm", type=float, help="virtual Fourier lens")
    plane.add_argument("--distance-mm", type=float, help="forward Fresnel propagation through air")
    dif.add_argument("--samples", type=int, default=128)
    dif.add_argument("--padding", type=int, default=4)
    dif.add_argument("--diameter-mm", type=float, help="diameter of a circular stop")
    dif.add_argument("--slit-mm", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"))
    dif.add_argument("--radius-mm", type=float, help="radius for encircled energy in the observation plane")
    dif.add_argument("--mfd-um", type=float, help="project onto a centred Gaussian fibre mode of this diameter in um")
    dif.add_argument("--png", help="also draw the propagated irradiance in a new PNG")
    dif.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)

    image = command("irradiance", _cmd_irradiance, help="bin geometric ray power per square mm on a detector or monitor")
    image.add_argument("scene")
    image.add_argument("detector")
    image.add_argument("--bins", nargs=2, type=int, metavar=("NX", "NY"), help="default: 64 by 64")
    image.add_argument("--pixel-roi", nargs=4, type=int, metavar=("LEFT", "BOTTOM", "NX", "NY"),
                       help="use a rectangular camera's native pixels, starting at zero in the lower left")
    image.add_argument("--size-mm", nargs=2, type=float, metavar=("WIDTH", "HEIGHT"), help="default: full aperture")
    image.add_argument("--center-mm", nargs=2, type=float, metavar=("X", "Y"))
    image.add_argument("--source")
    image.add_argument("--wavelength-nm", type=float)
    image.add_argument("--direction", choices=("both", "forward", "backward"), default="both")
    image.add_argument("--rays", type=int, help="override the ray count of every source")
    image.add_argument("--batch-size", type=int, default=65536, help="rays per batch for streaming images (65536)")
    image.add_argument("--sequential", action="store_true", help="trace a fixed lens prescription in surface order")
    image.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)
    image.add_argument("--no-blocking", action="store_true", help="let rays pass through hardware")
    image.add_argument("--png", help="also draw the detector map in a new PNG file")

    w = command("beam", _cmd_beam, help="the traced field at one detector: beam size, waist, M^2, fibre coupling, and an image")
    w.add_argument("scene")
    w.add_argument("--batch-size", type=int, help="trace coherent rays in batches of this size")
    w.add_argument("--memory-mb", type=int, help="budget for coherent batch work arrays in MiB")
    w.add_argument("--field-quality", choices=FIELD_QUALITIES, default="full",
                   help=quality_help + " A requested PNG always uses full measurements.")
    w.add_argument("detector", help="name of the detector or monitor")
    w.add_argument("--direction", choices=("forward", "backward", "both"), default="both",
                   help="select one recorded crossing direction on a monitor before tracing the field")
    w.add_argument("--source", default=None, help="only this source's light (needed when several reach the detector)")
    w.add_argument("--png", default=None, help="also write the intensity, the beam through its waist and its profiles here")
    w.add_argument("--device", default="auto", help=_DEVICE)
    w.add_argument("--rays", type=int, default=None, help="override the ray count of every source")
    w.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)
    w.add_argument("--no-blocking", action="store_true", help="let rays pass through mounts, posts and other hardware")

    o = command("optimize", _cmd_optimize, help="solve the scene's optimize block: move what it allows until its targets are met")
    o.add_argument("scene")
    o.add_argument("--installed", action="store_true", help="keep mounted hardware on its installed supports")
    o.add_argument("-o", "--output", default=None, help="write the solved scene here (the input with only the varied numbers changed)")
    o.add_argument("--png", default=None, help="also write a before/after image of the target detectors to this path")
    o.add_argument("--max-iterations", type=int, default=40)
    o.add_argument("--strategy", choices=("active-set", "projected", "hybrid", "poll"),
                   help="targets use active-set or projected, scalar objectives use hybrid or poll")
    o.add_argument("--search-report", action="store_true", help="include search history and verification details")
    o.add_argument("--starts", type=int, default=1, help="scalar search starts sharing the iteration limit")
    o.add_argument("--ray-stage", type=int, action="append", default=[], dest="ray_stages",
                   help="coarse rays per sampled source before full-resolution alignment (repeat in increasing order)")
    _collision_options(o)
    o.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)

    v = sub.add_parser("view", aliases=["edit", "gui"], help="open the design workspace, a scene or a recorded session")
    v.set_defaults(func=_cmd_view)
    v.add_argument("--workspace", type=Path, metavar="DIR", help="design library (default saved home or ~/OptoMech)")
    launch = v.add_mutually_exclusive_group()
    launch.add_argument("--no-browser", action="store_true", help="serve the workspace without opening a window")
    launch.add_argument("--browser", action="store_true", help="use the default browser instead of the desktop window")
    v.add_argument("scene", nargs="?", default=None)
    v.add_argument("--session", default=None, metavar="DIR",
                   help="replay an agent session recorded by optomech.view.recording, call by call")
    v.add_argument("--port", type=int, default=8765)
    v.add_argument("--field-quality", choices=FIELD_QUALITIES,
                   help="initial field profile quality (default: saved preference or progressive)")
    v.add_argument("--device", default="auto", help=_DEVICE)
    v.add_argument("--rays", type=int, default=None, help="override the ray count of every source")
    v.add_argument("--allow-large", action="store_true", help=_ALLOW_LARGE)

    b = command("bom", _cmd_bom, help="print the parts list for a scene")
    b.add_argument("scene")

    m = command("mounts", _cmd_mounts, help="suggest hardware for named optics or all unmounted optics")
    m.add_argument("scene")
    m.add_argument("names", nargs="*", metavar="ELEMENT")
    m.add_argument("--vendor", help="preferred hardware vendor, allowing compatible commercial alternatives")

    s = command("step", _cmd_step, help="write a STEP assembly and check the solid bodies for collisions")
    s.add_argument("scene")
    s.add_argument("-o", "--output", required=True, help="path of the .step file to write")
    s.add_argument("--no-holes", action="store_true", help="leave the tapped holes out of the breadboard body")
    s.add_argument("--no-vendor", action="store_true", help="use the simplified models even when vendor STEP bodies are cached")

    f = command("fetch", _cmd_fetch, help="download the vendor STEP files of named parts into the local cache, slowly")
    f.add_argument("parts", nargs="*", help="part numbers")
    f.add_argument("--scene", default=None, help="also fetch every part this scene file uses")
    f.add_argument("--delay", type=float, default=30.0, help="seconds to wait between downloads (default 30)")
    f.add_argument("--force", action="store_true", help="download again even if cached")
    f.add_argument("--from", dest="from_file", default=None, metavar="FILE",
                   help="take this part's STEP file from a path on this machine (saved by hand from the vendor's page) "
                        "instead of downloading it")

    a = command("audit", _cmd_audit, help="compare catalog records with their vendor STEP bodies")
    a.add_argument("parts", nargs="*", help="part numbers (default: all)")
    a.add_argument("--record", action="store_true",
                   help="store each named part's outcome in its record (date, verdict, measured values, file hash), "
                        "so the record stays checked where the vendor file is not available")

    la = command("lens-audit", _cmd_lens_audit, help="compare a catalog lens record with the vendor's Zemax (.zmx, .zar) or CODE V (.seq) file")
    la.add_argument("part", help="part number of a catalog lens")
    la.add_argument("file", help="path of the lens file on this machine")
    la.add_argument("--element", type=int, default=None, help="which glass element of the file (1, 2, ...) when it holds several")

    library = command("lens-library", _cmd_lens_library, help="review local Zemax and CODE V files as catalog drafts")
    library.add_argument("directory", help="recursively scan this directory without installing parts")
    library.add_argument("--vendor", help="vendor for the draft records")

    li = command("lens-import", _cmd_lens_import, help="turn a Zemax or CODE V lens file into a draft catalog record")
    li.add_argument("file", help="path of the lens file on this machine")
    li.add_argument("-o", "--output", default=None, help="write the record here (.yaml); without it the YAML is in the JSON output")
    li.add_argument("--part-number", default=None, help="default: the first word of the file's lens name, else the file name")
    li.add_argument("--vendor", default=None)
    li.add_argument("--element", type=int, default=None, help="which glass element of the file (1, 2, ...) when it holds several")
    li.add_argument("--reverse", action="store_true", help="turn the lens around: the file's last face becomes r1")
    li.add_argument("--force", action="store_true", help="replace the output file if it exists")

    c = command("catalog", _cmd_catalog, help="open the catalog audit page: vendor body, engine model and part frame per part")
    c.add_argument("--port", type=int, default=8766)

    command("mcp", _cmd_mcp, help="serve the engine to an agent as an MCP server, over stdin and stdout")

    audit = command("audit-dimensions", _cmd_dimensions, help="compare catalog dimensions with recorded STEP measurements")
    audit.add_argument("parts", nargs="*", metavar="PART")
    audit.add_argument("--tolerance-mm", type=float, default=0.05)

    p = command("parts", _cmd_parts, help="list catalog parts")
    p.add_argument("--vendor", default=None, help="only this vendor's parts: Thorlabs, Edmund Optics, Generic (generated, not sold)")

    g = command("generic", _cmd_generic, help="the generated vendor (catalog/generic): name the records that differ from "
                                       "what the generator gives, or rewrite them")
    g.add_argument("--write", action="store_true", help="replace the records by the generator's output")

    args = parser.parse_args(argv)
    args.standalone = argv is None
    try:
        if hasattr(args, "collision_mode"):
            args.collision_mode = collision_mode(args.collision_mode, args.vendor_bodies)
        out = args.func(args)
    except (SceneError, catalog.CatalogError, RuntimeError) as e:
        error: dict = {"error": str(e)}
        if hasattr(e, "diagnostics"):
            error["diagnostics"] = e.diagnostics
        print(json.dumps(error, indent=2))
        return 2
    except ModuleNotFoundError as e:
        if e.name not in CAD_MODULES:
            raise
        print(json.dumps({"error": CAD_MISSING}, indent=2))
        return 2
    if out is not None:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
