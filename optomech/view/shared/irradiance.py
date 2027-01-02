"""Geometric and diffracted irradiance maps for both front ends."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from ...analysis.irradiance import irradiance
from ...engine.trace import trace
from ...scene import Scene, SceneError

if TYPE_CHECKING:
    from ...sequential.design import PreparedPrescription


def detector_image(scene: Scene | PreparedPrescription, detector: str, *, png_path: str | None = None, blocking: bool = True,
                   **options) -> dict:
    """Skip neighbour rays, field sums and segment storage even for a Gaussian or a fibre face."""
    target = _new_png(png_path)
    if isinstance(scene, Scene):
        report = irradiance(scene, None, detector, blocking=blocking, **options)
    else:
        if detector != scene.detector:
            raise SceneError(f"the prescription's image plane is '{scene.detector}'")
        report = scene.irradiance(**options)
        report["diagnostics"] = ["Traced the fixed prescription without optimization."] if getattr(scene.spec, "optimize", None) else []
    if target is not None:
        _save(report, target, image_png(report))
    return report


def _new_png(png_path: str | None) -> Path | None:
    target = Path(png_path).expanduser() if png_path is not None else None
    if target is not None and (target.suffix.lower() != ".png" or target.exists()):
        raise SceneError(f"choose a new writable .png path, got '{target}'")
    return target


def _save(report: dict, target: Path, image: bytes) -> None:
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(image)
    except OSError as exc:
        raise SceneError(f"cannot create '{target}', choose a new writable .png path: {exc}") from None
    report["png"] = str(target.resolve())


def physical_image(scene: Scene, detector: str, *, source: str, width_mm: float | None, samples: int, padding: int,
                   solver: str = "auto", output_width_mm: float | None = None, plane_widths_mm: dict[str, float] | None = None,
                   png_path: str | None = None, tolerance: float | None = None, max_samples: int | None = None) -> dict:
    """Share a compact report across CLI and MCP, keeping the complex grid in Python."""
    from ...analysis.physical import physical_optics

    target = _new_png(png_path)
    image = physical_optics(scene, detector, source=source, width_mm=width_mm, samples=samples, padding=padding,
                            solver=solver, output_width_mm=output_width_mm, plane_widths_mm=plane_widths_mm,
                            tolerance=tolerance, max_samples=max_samples)
    report = image.report
    if target is not None:
        intensity = image.irradiance
        width_mm = report["width_mm"]
        samples = report["samples"]
        center = float((image.x_mm[0] + image.x_mm[-1]) / 2)
        pixels = dict(detector=detector, source=source, bins=[samples, samples], wavelength_nm=report["wavelength_nm"],
                      center_mm=[center, center], size_mm=[width_mm, width_mm],
                      effective_direction="detector axes" if report["solver"] == "mesh" else "transported source axes",
                      peak_power_per_mm2=report["peak_irradiance"], irradiance_per_mm2=intensity, binned_power=report["power"],
                      excluded_power=report["sampled_power"] - report["power"])
        _save(report, target, image_png(pixels, physical=True))
    return report


def diffraction_image(scene: Scene, detector: str, *, source: str, width_mm: float,
                      focal_length_mm: float | None = None, distance_mm: float | None = None,
                      samples: int = 128, padding: int = 4, diameter_mm: float | None = None,
                      slit_mm: tuple[float, float] | None = None, radius_mm: float | None = None,
                      png_path: str | None = None, mfd_um: float | None = None) -> dict:
    """Compute central cuts in a virtual Fourier or Fresnel plane downstream of one pupil."""
    import numpy as np

    from ...analysis.diffraction import _backend, _grid_size, focus, fresnel
    from ...analysis.pupil import sample_pupil

    target = _new_png(png_path)
    if (distance_mm is None) == (focal_length_mm is None):
        raise SceneError("give exactly one of distance_mm (free space) or focal_length_mm (Fourier lens)")
    _grid_size(samples, padding)
    _backend()
    scene = scene.with_direction(detector, "forward", configure=True).without_couplings()
    result = trace(scene, wave=True, record_segments=False)
    pupil = sample_pupil(scene, result, detector, source=source, width_mm=width_mm, samples=samples)
    options: dict = dict(pitch_mm=pupil.pitch_mm, wavelength_nm=pupil.wavelength_nm,
                         padding=padding, diameter_mm=diameter_mm, slit_mm=slit_mm)
    if distance_mm is not None:
        image = fresnel(pupil.field, distance_mm=distance_mm, **options)
    else:
        assert focal_length_mm is not None
        image = focus(pupil.field, focal_length_mm=focal_length_mm, **options)
    intensity = image.irradiance
    n = len(intensity)
    c = n // 2
    axis = image.axis_mm
    peak = float(intensity.max())
    iy, ix = np.unravel_index(intensity.argmax(), intensity.shape)
    power = image.power
    report = dict(backend="HCIPy", version=image.backend_version, model="scalar Fraunhofer",
                  pupil=pupil.metadata, wavelength_nm=image.wavelength_nm, focal_length_mm=image.focal_length_mm,
                  padding=padding, diameter_mm=diameter_mm, slit_mm=list(slit_mm) if slit_mm else None,
                  input_power=image.input_power, transmitted_power=image.transmitted_power, focal_power=power,
                  pitch_mm=image.pitch_mm, axis_mm=axis.tolist(), peak_power_per_mm2=peak,
                  peak_mm=[float(axis[ix]), float(axis[iy])], horizontal_per_mm2=intensity[c, :].tolist(),
                  vertical_per_mm2=intensity[:, c].tolist(), diagnostics=result.notes)
    if distance_mm is not None:
        del report["focal_length_mm"], report["focal_power"]
        report.update(model="scalar Fresnel", distance_mm=distance_mm, window_power=power,
                      outside_window_power=max(0., image.transmitted_power-power),
                      boundary_power_fraction=image.boundary_power_fraction,
                      horizontal_y_mm=float(axis[c]), vertical_x_mm=float(axis[c]))
        if image.boundary_power_fraction is not None and image.boundary_power_fraction > 1e-4:
            report["diagnostics"].append(
                f"At '{detector}' + {distance_mm:g} mm the padded boundary contains "
                f"{image.boundary_power_fraction:.3g} of transmitted power. Increase padding and check for wraparound.")
    if mfd_um is not None:
        from ...analysis.fiber import fiber_overlap

        report["fiber"] = fiber_overlap(image, mfd_um)
    if radius_mm is not None:
        report.update(radius_mm=radius_mm, encircled_energy=image.encircled_energy(radius_mm))
    if target is not None:
        size = n * image.pitch_mm
        pixels = dict(detector=detector, source=source, bins=[n, n], wavelength_nm=image.wavelength_nm,
                      center_mm=[float((axis[0]+axis[-1])/2)]*2, size_mm=[size, size], effective_direction="forward",
                      peak_power_per_mm2=peak, irradiance_per_mm2=intensity, binned_power=power,
                      excluded_power=max(0., image.input_power - image.transmitted_power))
        _save(report, target, image_png(pixels, focal=True, near=distance_mm is not None))
    return report


def image_png(report: dict, *, focal: bool = False, near: bool = False, physical: bool = False) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LogNorm
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(8, 6.4), dpi=150, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ink, muted = "#172d40", "#485f70"
    nx, ny = report["bins"]
    x, y = report["center_mm"]
    w, h = report["size_mm"]
    source = report["source"] or "All sources"
    wavelength = report["wavelength_nm"]
    band = f"{wavelength:g} nm" if wavelength is not None else "all wavelengths"
    if physical:
        title, power, lost = "Physical optics irradiance", "Window power", "Sampled power loss"
    elif near:
        title, power, lost = "HCIPy Fresnel irradiance", "Window power", "Masked"
    elif focal:
        title, power, lost = "HCIPy focal irradiance", "Focal power", "Masked"
    else:
        title, power, lost = "Geometric irradiance", "Power in window", "Outside"
    fig.text(.105, .925, f"{title}  /  {report['detector']}", color=ink,
             fontsize=16, weight="bold", parse_math=False)
    fig.text(.105, .873, f"{source}    /    {band}    /    {report['effective_direction']}    /    {nx} x {ny} pixels",
             fontsize=10, color=muted, parse_math=False)
    ax = fig.add_axes((.105, .19, .665, .61))
    bar = fig.add_axes((.805, .19, .026, .61))
    peak = report["peak_power_per_mm2"]
    # A linear display hides the side lobes of a hard aperture. Only the plot clips its dynamic range.
    scale = {"norm": LogNorm(peak * 1e-5, peak, clip=True)} if (focal or physical) and peak else {"vmin": 0, "vmax": peak or 1}
    image = ax.imshow(report["irradiance_per_mm2"], origin="lower", extent=(x-w/2, x+w/2, y-h/2, y+h/2),
                      interpolation="nearest", cmap="inferno", **scale)
    if not peak:
        ax.text(.5, .5, "No power in window", transform=ax.transAxes, ha="center", va="center", color="white")
    fig.colorbar(image, cax=bar, label="Power per square mm", ticks=None if peak else [0])
    ax.set_xlabel("Local x (mm)", color=ink, labelpad=6)
    ax.set_ylabel("Local y (mm)", color=ink, labelpad=6)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(6))
    ax.tick_params(colors=muted)
    fig.text(.105, .04, f"{power}   {report['binned_power']:.6g}        "
             f"{lost}   {report['excluded_power']:.6g}        Peak   {peak:.6g} per square mm",
             fontsize=10, color=ink)
    out = BytesIO()
    canvas.print_figure(out, format="png", bbox_inches="tight", pad_inches=.25)
    return out.getvalue()
