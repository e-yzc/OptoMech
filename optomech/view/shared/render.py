"""Static top and side views of a traced scene, for people and for agents to look at."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from ...analysis.field_quality import FieldReport, Preview
from ...analysis.irradiance import Irradiance
from ...engine.trace import TraceResult
from ...scene import Scene, SceneError, surface_sag_xy
from ...scene.output import check_output


def _wavelength_rgb(nm: float) -> tuple[float, float, float]:
    if nm < 380 or nm > 750:
        return (0.5, 0.5, 0.5)
    if nm < 440:
        return ((440 - nm) / 60, 0.0, 1.0)
    if nm < 490:
        return (0.0, (nm - 440) / 50, 1.0)
    if nm < 510:
        return (0.0, 1.0, (510 - nm) / 20)
    if nm < 580:
        return ((nm - 510) / 70, 0.85, 0.0)
    if nm < 645:
        return (1.0, (645 - nm) / 65 * 0.85, 0.0)
    return (1.0, 0.0, 0.0)


def _profile(surface, axis_index: int, n: int = 25) -> np.ndarray:
    """World-space points along one diameter of a surface, following its sag."""
    lo, hi = -surface.aperture_radius, surface.aperture_radius
    if surface.aperture is not None:  # the extent of a shaped opening along this local axis
        coords = [p[axis_index] for p in surface.aperture.outline()]
        lo, hi = min(coords), max(coords)
    if axis_index == 0 and surface.aperture_cos != 1:
        lo, hi = lo / surface.aperture_cos, hi / surface.aperture_cos
    r = np.linspace(lo, hi, n, dtype=np.float64)
    z = np.array([surface_sag_xy(surface, v, 0.0) if axis_index == 0 else surface_sag_xy(surface, 0.0, v)
                  for v in r.tolist()], dtype=np.float64)
    local = np.zeros((n, 3), dtype=np.float64)
    local[:, axis_index], local[:, 2] = r, z
    R = np.array(surface.frame, dtype=np.float64).T
    return np.array(surface.origin, dtype=np.float64) + local @ R.T


# The most ghost segments a PNG draws (every k-th of those of the rays drawn): a bench of gratings and lenses can keep
# millions, which matplotlib would take minutes and gigabytes to draw, faint as they are.
GHOST_SEGMENTS_MAX = 20_000
GHOST_COLOR = "#c04fd0"


def _lines(a: np.ndarray, b: np.ndarray, i: int, j: int) -> Any:
    """Segments from a to b in the plane of world axes i and j, as LineCollection takes them: (n, 2, 2)."""
    return np.stack([a[:, [i, j]], b[:, [i, j]]], axis=1)


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def png_target(path: str | Path, *protected: str | Path | None) -> Path:
    """Validate the actual figure filename, including the default suffix, before writing any output."""
    target = Path(path)
    if not target.suffix and target.name:
        target = target.with_suffix(".png")
    if target.suffix.lower() != ".png":
        raise SceneError(f"choose a .png path for the image, got '{path}'")
    try:
        check_output(target, "PNG")
        for other in protected:
            if other is None:
                continue
            a, b = target.resolve(), Path(other).resolve()
            # On a case-insensitive volume the two outputs can alias even before either exists.
            if a == b or (sys.platform == "darwin" and str(a).casefold() == str(b).casefold()) or (
                    a.exists() and b.exists() and a.samefile(b)):
                raise SceneError(f"choose different paths for the PNG, scene and other outputs. '{target}' overlaps '{other}'")
    except OSError as e:
        raise SceneError(f"cannot check PNG path '{target}': {e}") from None
    return target


@contextmanager
def _png_file(target: Path, *, replace: bool):
    """Publish a complete image. Exclusive outputs must stay exclusive even if another writer wins."""
    try:
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            tmp = Path(folder) / "image.png"
            yield tmp
            if replace:
                current = check_output(target, "PNG")
                if current is not None:
                    tmp.chmod(current.st_mode & 0o777)
                tmp.replace(target)
            else:
                os.link(tmp, target)
    except OSError as e:
        raise SceneError(f"cannot write PNG to '{target}': {e}") from None


def _save_figure(plt, fig, path: str | Path) -> Path:
    try:
        target = png_target(path)
        fig.tight_layout()
        with _png_file(target, replace=True) as tmp:
            fig.savefig(tmp, dpi=130, format="png")
        return target
    finally:
        plt.close(fig)


def render_irradiance(image: Irradiance, path: str | Path) -> Path:
    """One PNG pixel per sensor pixel, positive local y up, linear black to white at peak irradiance."""
    if Path(path).suffix.lower() != ".png":
        raise SceneError("choose a new .png path for the irradiance image")
    target = png_target(path)
    with _png_file(target, replace=False) as tmp:
        _pyplot().imsave(tmp, image.values, format="png", origin="lower", cmap="gray", vmin=0)
    return target


def render_png(scene: Scene, res: TraceResult, path: str | Path, max_rays: int = 400) -> Path:
    from matplotlib.collections import LineCollection

    plt = _pyplot()
    ids = np.unique(res.seg_ray)
    if ids.size > max_rays:
        ids = ids[:: math.ceil(ids.size / max_rays)]
    m = np.isin(res.seg_ray, ids)
    a, b, wl = res.seg_start[m], res.seg_end[m], res.seg_wavelength_nm[m]
    nm, inverse = np.unique(wl, return_inverse=True)
    colors = np.array([_wavelength_rgb(w) for w in nm.tolist()], dtype=np.float64).reshape(-1, 3)[inverse.ravel()]
    ghost = None
    if res.ghost_segments:  # ghost rays of the same rays, faint, at most GHOST_SEGMENTS_MAX of them
        g = res.ghost_segments
        gi = np.nonzero(np.isin(g["ray"], ids))[0]
        if gi.size > GHOST_SEGMENTS_MAX:
            gi = gi[:: math.ceil(gi.size / GHOST_SEGMENTS_MAX)]
        ghost = g["start"][gi], g["end"][gi]
    styles = {"ideal": "#c98a00", "refract": "#1f6fb2", "mirror": "#333333", "split": "#7a3fb0", "filter": "#c0392b", "detector": "#2a8f4f", "monitor": "#8fd1a8", "absorber": "#000000",
              "phase": "#4f6b8a", "phase_mirror": "#16324f", "polarizer": "#3d4450", "waveplate": "#7da35a",
              "faraday": "#a0402a", "pbs": "#5b2fa0"}

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), height_ratios=[3, 1])
    for ax, (i, j, label) in zip(axes, [(0, 1, "y (mm)  top view"), (0, 2, "z (mm)  side view")]):
        if ghost is not None and len(ghost[0]):  # under the light itself: there are many more of them
            ax.add_collection(LineCollection(_lines(*ghost, i, j), colors=GHOST_COLOR, linewidths=0.3, alpha=0.04,
                                             zorder=1))
        ax.add_collection(LineCollection(_lines(a, b, i, j), colors=colors, linewidths=0.5, alpha=0.5, zorder=2))
        for s in scene.surfaces:
            for axis_index in (0, 1):
                pts = _profile(s, axis_index)
                ax.plot(pts[:, i], pts[:, j], color=styles[s.kind], linewidth=1.8)
        for el in scene.elements:
            ax.annotate(el.name, (el.position[i], el.position[j]), textcoords="offset points", xytext=(5, 7), fontsize=8)
        for src in scene.sources:
            ax.plot(src.position[i], src.position[j], marker="*", color="#c0392b", markersize=9)
            ax.annotate(src.name, (src.position[i], src.position[j]), textcoords="offset points", xytext=(5, -12), fontsize=8)
        ax.set_ylabel(label)
        # Every element and source in view, with room for its label, even where escaping rays reach further.
        anchors = [el.position for el in scene.elements] + [src.position for src in scene.sources]
        ax.update_datalim([(q[i] + d, q[j] + d) for q in anchors for d in (-15, 15)])
        ax.set_aspect("equal", adjustable="datalim")
        ax.autoscale_view()
        ax.grid(True, linewidth=0.3, alpha=0.5)
    axes[1].set_xlabel("x (mm)")
    axes[0].set_title(scene.name)
    return _save_figure(plt, fig, path)


def render_optimization(problem, start, end, history, path: str | Path) -> Path:
    """Before and after of an optimization: where the rays land on each target detector, and the merit per iteration."""
    from ...optimize.residuals import measure as target_measure

    plt = _pyplot()
    detectors = list(dict.fromkeys((t.at, t.source) for t in problem.targets))
    fig, axes = plt.subplots(len(detectors) + 1, 2, figsize=(9, 4.2 * len(detectors) + 3), squeeze=False,
                             height_ratios=[4.2] * len(detectors) + [3])
    for row, (name, source) in zip(axes, detectors):
        target = next(t for t in problem.targets if (t.at, t.source) == (name, source))
        references = [t.reference for t in problem.targets if (t.at, t.source) == (name, source) and t.reference]
        for ax, run, label, color in zip(row, (start, end), ("before", "after"), ("#8a8a8a", "#1f6fb2")):
            h = problem.hits(run, target)
            title = f"{name}{f' ({source})' if source else ''}, {label}"
            if h is None:
                ax.set_title(f"{title}: no light")
                continue
            ax.scatter(h["x"] * 1e3, h["y"] * 1e3, s=3, color=color, linewidths=0)
            radius = 1e3 * float(target_measure(h, "rms_radius_mm")[0])
            lines = [f"Geometric RMS radius {radius:.3g} um, {h['x'].size} rays"]
            for ref in dict.fromkeys(references):
                rms = round(float(target_measure(h, "wavefront_rms_waves", ref)[0]), 9)
                lines.append(f"Power-weighted wavefront ({ref}) {rms:.3g} waves RMS")
            ax.set_title("\n".join([title, *lines]), fontsize=9)
            ax.set_xlabel("x on the detector (um)")
            ax.set_ylabel("y (um)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, linewidth=0.3, alpha=0.5)
    gs = axes[-1, 0].get_gridspec()
    for ax in axes[-1]:
        ax.remove()
    ax = fig.add_subplot(gs[-1, :])
    ax.semilogy(range(len(history)), [max(m, 1e-12) for m in history], marker="o", color="#1f6fb2")
    ax.axhline(1, color="#c0392b", linewidth=0.8, linestyle="--")
    ax.set_xlabel("iteration")
    ax.set_ylabel("merit (target errors in tolerances)")
    ax.grid(True, which="both", linewidth=0.3, alpha=0.5)
    fig.suptitle(problem.scene.name)
    return _save_figure(plt, fig, path)


def trace_beam(scene: Scene, batch_size: int | None, memory_mb: int | None, *, block: bool,
               device: str = "auto") -> TraceResult:
    """Share the beam command's trace selection with MCP."""
    if batch_size is None and memory_mb is None:
        from ...engine.trace import trace

        return trace(scene, device=device, block=block, wave=True)
    from ...engine.stream import trace_coherent

    return trace_coherent(scene, batch_size=2048 if batch_size is None else batch_size,
                          memory_mb=memory_mb, block=block)


def beam_hits(scene: Scene, res: TraceResult, detector: str, source: str | None = None) -> dict:
    """The hits at a detector that carry the traced field, of one source if named. Raises SceneError if none do."""
    names = [e.name for e in scene.elements if e.type in ("detector", "monitor")]
    if detector not in names:
        raise SceneError(f"'{detector}' is not a detector or monitor of this scene; those are {names}")
    if source is not None and source not in res.chief_ray_ids:
        raise SceneError(f"'{source}' is not a source of this scene; those are {list(res.chief_ray_ids)}")
    hits = res.detector_hits.get(detector)
    if hits is not None and len(scene.sources) > 1:
        from ..bench.payload import _source_of

        # beam_source identifies only surviving beamlets. Ray ids identify every contributor,
        # including geometric sources and sources that lost their beamlets.
        starts, sources = _source_of(res)
        owners = np.searchsorted(starts, hits["ray"], side="right") - 1
        if source is None:
            lit = np.unique(owners[hits["power"] > 0])
            if len(lit) > 1:
                raise SceneError(f"the light of several sources reaches '{detector}'. Choose one with --source "
                                 "or the source argument of beam_profile")
            keep = np.isin(owners, lit)
        else:
            keep = owners == sources.index(source)
        if not keep.all():
            hits = {k: v[keep] for k, v in hits.items()}
    if (hits is None or "beam_source" not in hits
            or not float(hits["power"][hits["beam_source"] >= 0].sum()) > 1e-300):
        raise SceneError(f"no traced field reaches '{detector}'. The field is traced for 'gaussian' sources and for "
                         "collimated ones with 'diffraction: true'. Check that such a source's light arrives there")
    along = hits["dir"][hits["power"] > 0, 2]
    if (along > 0).any() and (along < 0).any():
        raise SceneError(f"'{detector}' records light in both directions. Use --direction forward or backward "
                         "for beam, or set direction: forward or direction: backward on the monitor")
    return hits


def beam_report(hits: dict, res: TraceResult, detector: str, source: str | None, *,
                field_quality: str = "full", on_preview: Preview | None = None) -> dict:
    """Report a selected beam. Progressive sends the fast measurements to on_preview before fitting."""
    from ...analysis.report import _power, fiber_block, field_diagnostics, fields, wave_report

    quality = FieldReport(field_quality, on_preview)
    wave = wave_report(hits, fields(res), quality=quality)
    ray_power = _power(hits["power"].sum())
    direction = "forward" if (hits["dir"][hits["power"] > 0, 2] > 0).any() else "backward"
    power = None if "skipped" in wave else wave.get("port_power", ray_power)
    out = {"detector": detector, "direction": direction, **({"source": source} if source else {}),
           "power": power, **({"ray_power": ray_power} if power is None or "port_power" in wave else {}),
           "wave": wave, **({"fiber": fiber_block(hits, wave)} if "chief_Q" in hits else {})}
    out["diagnostics"] = [*res.notes, *field_diagnostics(hits, res, detector, out)]
    return quality.finish(out)


def render_beam(scene: Scene, hits: dict, detector: str, path: str | Path, *, report: dict | None = None,
                result: TraceResult | None = None) -> Path:
    """The traced field at a detector: its intensity in the detector plane with the fibre mode if it has one,
    the beam along the detector axis through its waist (in air, without the optics around it), and its profiles."""
    from ... import wave
    from ...analysis.measures import fields, measured_beam
    from ...analysis.report import fiber_report, field_limit

    groups = fields(result).groups(hits) if result is not None else wave.groups(hits)
    reason = field_limit(groups)
    if reason:
        raise SceneError(f"cannot draw the field at '{detector}': {reason}")
    b = groups[0]
    try:
        mo = wave.moments(b)
    except wave.FieldError as e:
        raise SceneError(f"cannot draw the field at '{detector}': {e}") from None
    x2, xt, t2 = mo.x2, mo.xt, np.maximum(mo.t2, 1e-30)
    sx, sy = (float(v) for v in np.sqrt(x2))
    cx, cy = (float(v) for v in mo.centre)
    mode = wave.mode_radius(hits, b) if "mode_radius_mm" in hits else None
    um = 1e3
    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # 1. intensity in the detector plane
    h = 3.2 * max(sx, sy, mode / 2 if mode else 0)
    ox, oy = (0.0, 0.0) if mode else (cx, cy)
    if mode:
        h = max(h, abs(cx) + 3.2 * sx, abs(cy) + 3.2 * sy)
    image = wave.intensity(b, ox, oy, h, h, 161)
    ax = axes[0]
    ext = [(ox - h) * um, (ox + h) * um, (oy - h) * um, (oy + h) * um]
    ax.imshow(image, origin="lower", extent=ext, cmap="magma")
    ax.scatter(hits["x"] * um, hits["y"] * um, s=1.5, color="#6fd3ff", alpha=0.35, linewidths=0, label="rays")
    if mode:
        t = np.linspace(0, 2 * math.pi, 200)
        ax.plot(mode * um * np.cos(t), mode * um * np.sin(t), "--", color="#7dff9a", linewidth=1,
                label=f"fibre mode, 1/e$^2$ radius {mode * um:.3g} um")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("x on the detector (um)")
    ax.set_ylabel("y (um)")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.6)
    ax.set_title("intensity of the traced field", fontsize=10)

    # 2. along the axis: |E|^2 along local x through the centre, each plane scaled to its own peak
    zr = float(max(math.sqrt(max(float(x2[0] - xt[0] ** 2 / t2[0]), 0.0)), 1e-12) / math.sqrt(float(t2[0])))
    zw = float(-xt[0] / t2[0])
    z0, z1 = min(0.0, zw - 3 * zr), max(0.0, zw + 3 * zr)
    zs = np.linspace(z0, z1, 121, dtype=np.float64)
    sigma = np.sqrt(np.maximum(x2[0] + 2 * zs * xt[0] + zs * zs * t2[0], 0))
    tilt = float(mo.tilt[0])
    hx = 1.6 * float(2 * sigma.max())
    xs = np.linspace(-hx, hx, 161, dtype=np.float64)
    cols = []
    for z in zs.tolist():
        bz = b.propagate(z)
        centre = cx + tilt * z
        I = wave.field_at(bz, np.stack([centre + xs, np.full_like(xs, cy + float(mo.tilt[1]) * z)], -1))
        cols.append(I / max(float(I.max()), 1e-300))
    ax = axes[1]
    ax.imshow(np.stack(cols, 1), origin="lower", aspect="auto", cmap="magma",
              extent=[z0 * um, z1 * um, -hx * um, hx * um])
    ax.plot(zs * um, 2 * sigma * um, "--", color="#7dff9a", linewidth=1, label="1/e$^2$ radius, from the moments")
    ax.plot(zs * um, -2 * sigma * um, "--", color="#7dff9a", linewidth=1)
    ax.axvline(0, color="white", linewidth=0.8, linestyle=":", label="detector plane")
    ax.set_xlabel("along the detector axis (um)")
    ax.set_ylabel("x, about the beam centre (um)")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.6)
    ax.set_title("through the waist, in air (each plane to its own peak)", fontsize=10)

    # 3. profiles through the centre
    ax = axes[2]
    r = np.linspace(-3.2 * max(sx, sy), 3.2 * max(sx, sy), 301, dtype=np.float64)
    for name, pts, s_, color in (("x", np.stack([cx + r, np.full_like(r, cy)], -1), sx, "#1f6fb2"),
                                 ("y", np.stack([np.full_like(r, cx), cy + r], -1), sy, "#c0392b")):
        I = wave.field_at(b, pts)
        ax.plot(r * um, I / max(float(I.max()), 1e-300), color=color, label=f"along {name}")
        ax.plot(r * um, np.exp(-r * r / (2 * s_ * s_)), ":", color=color, linewidth=1,
                label="Gaussian of the same 4-sigma width")
    ax.set_xlabel("from the beam centre (um)")
    ax.set_ylabel("intensity / peak")
    ax.legend(fontsize=7)
    ax.grid(True, linewidth=0.3, alpha=0.5)
    ax.set_title("profiles in the detector plane", fontsize=10)

    beam = None if b.flat else measured_beam(hits, b)
    # Each panel is scaled to its own peak, so the power goes in the title: a dark port's field cancels evenly and
    # keeps a bright port's shape.
    power = report["power"] if report is not None else float(wave.port_power(hits, [b])[0])
    basis = "port" if wave.path_count(b) > 1 else "ray"
    title = f"{scene.name}: '{detector}'   {basis} power {power:.4g} (each panel to its own peak)"
    if beam is not None:
        d, wd, ws, m2 = (beam[k] for k in ("beam_diameter_mm", "waist_diameter_mm", "waist_shift_mm", "m2"))
        title += (f"   4-sigma diameter {d[0] * um:.4g} x {d[1] * um:.4g} um, waist {wd[0] * um:.4g} x {wd[1] * um:.4g} um "
                  f"at {ws[0] * um:+.4g} um, M$^2$ {float(m2[0]):.3f} x {float(m2[1]):.3f}")
    if mode:
        if report is not None:
            fit = report.get("fiber", report["wave"])
        else:
            fit = fiber_report(hits) if "chief_Q" in hits else {}
            if not fit or fit.get("rough"):
                field_only = {k: v for k, v in hits.items() if not k.startswith("chief_")}
                try:
                    fit = {"coupling": float(wave.total_coupling(field_only, [b])[0])}
                except wave.ProjectionError:
                    fit = {}
        if "coupling" in fit:
            title += f"   {fit.get('model', 'field')} coupling {fit['coupling']:.4f}"
        else:
            title += "   coupling unavailable"
    fig.suptitle(title, fontsize=10)
    return _save_figure(plt, fig, path)
