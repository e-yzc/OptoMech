"""Wave quality, illumination and wavelength diagnostics."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import wave
from ..engine.trace import TraceResult
from ..scene import Scene

# Above this phase error (radians) the beamlets are too wide to resolve the field (wave.expansion_error). Set against
# independent references (a direct overlap of the traced wavefront with the fibre mode, and an exact angular-spectrum
# propagation): an f/4.8 singlet focused on a fibre (GPX12-018) couples 0.0037 more than
# the reference at 0.046 rad and 0.0001 more at 0.017; an LA1951 focused on another fibre 0.0055 more
# at 0.038; at 0.25 to 2.4 rad the coupling is 0.02 to 0.2 off. So below this limit a coupling is good to about 1%.
EXPANSION_LIMIT = 0.05


# Where the beam was cut on its way to a fibre (an aperture or an edge that stops part of it), the beamlets' field lacks
# a share s of the light that passed (wave.edge_share, as the beamlet width: rays^-1/2). The coupling is normalised to
# that light (wave.edge_power), which is right to first order in the width; what is left of the error is taken as
# EDGE_RESIDUAL times the coupling times s^2, and the field counts as blurred above EDGE_LIMIT of it. A Gaussian beam
# cut at its 1/e^2 radius (or at 0.6 of it) and focused on a matched fibre
# (couplings 0.86 and 0.51) is within 0.002 of the closed form where s is 0.06 to 0.24, and 0.006 off at s = 0.32 (0.013 where the beam is
# also wide in angle, NA 0.1, where the paraxial closed form itself is 0.003 off): 0.25 bounds those where s is large.
# Where it is small, what is left (up to 0.0012 at s = 0.06) is how the rays sample the cut, not the beamlets' blur.
EDGE_RESIDUAL = 0.25
EDGE_LIMIT = 0.005


def _edge(hits: dict[str, np.ndarray], gs: list) -> tuple[float, float]:
    """The largest share of the light missing at a cut edge among the sources (wave.edge_share), and at a fibre the
    largest error in coupling it leaves (EDGE_RESIDUAL; 0 at a detector without a fibre mode, where nothing is
    normalised to it). (0, 0) for a beam that was not cut."""
    at_fibre = "mode_radius_mm" in hits
    share = error = 0.0
    for b in gs:
        s = wave.edge_share(b)
        if s > 0:
            share = max(share, s)
            if not at_fibre:
                continue
            try:
                eta = wave.mode_share(wave.mode_overlaps(b, wave.mode_radius(hits, b)))
            except wave.FieldError:
                continue
            error = max(error, EDGE_RESIDUAL * eta * s * s)
    return share, error


def rays_needed(hits: dict[str, np.ndarray], gs: list | None = None) -> int | None:
    """The rays per wave source that would bring the beamlets' spread error at this detector to 0.6 of
    EXPANSION_LIMIT (wave.attach, beam_rays_per_radian), and the coupling error left at a cut edge (_edge, which goes as
    1 / rays) to 0.6 of EDGE_LIMIT, in hundreds; None when neither is what keeps the field from being resolved (more
    rays would not help) or the hits carry no estimate. gs: wave.groups(hits), where known."""
    if "beam_rays_per_radian" not in hits:
        return None
    gs = [b for b in (wave.groups(hits) if gs is None else gs) if b.power > 1e-300]
    need = 0.0
    spread = max((float((b.weight * b.spread).sum() / b.weight.sum()) if b.spread is not None else 0.0) for b in gs) \
        if gs else 0.0
    if spread > EXPANSION_LIMIT:
        per = float(hits["beam_rays_per_radian"][hits["beam_owner"] >= 0].max())
        need = per * (0.6 * EXPANSION_LIMIT) ** (-2 / 3)
    edge = _edge(hits, gs)[1]
    if edge > EDGE_LIMIT and "beam_edge_rays" in hits:
        rays = hits["beam_edge_rays"][hits["beam_owner"] >= 0]
        if rays.size and float(rays.min()) > 0:  # every source's beamlets narrow with more rays
            need = max(need, float(rays.max()) * edge / (0.6 * EDGE_LIMIT))
    if not need > 0:
        return None
    return int(math.ceil(need / 100) * 100)


def fiber_diagnostics(detector: str, fiber: dict, *, source: str | None = None, start: dict | None = None) -> list[str]:
    """Quality of the paraxial estimate in a report or at the two ends of an optimization."""
    who = f" for source '{source}'" if source else ""
    label = f"Paraxial fibre coupling at '{detector}'{who}"
    diagnostics = []
    for key in ("rough", "insufficient_fit_rays", "rank_deficient_fit", "clipped_mismatch"):
        initial = start is not None and key in start
        final = key in fiber
        if not (initial or final):
            continue
        stage = ""
        if start is not None:
            stage = " at the initial settings" if initial else " at the final settings"
            if initial and final:
                stage = " at both the initial and final settings"
        if key == "rough":
            fallback = ("This report shows the field coupling and keeps the estimate in 'paraxial_coupling'."
                        if fiber.get("model") == "field" else
                        "A full trace reports the field coupling instead when available.")
            diagnostics.append(f"{label} is rough{stage}. Aberration exceeds {wave.paraxial.ROUGH_WAVES:g} wave RMS. "
                               f"{fallback} The optimizer keeps the paraxial objective. "
                               "To optimize the field coupling, set coupling: {model: field}.")
        elif key == "insufficient_fit_rays":
            fewest = min(d[key] for d in (start, fiber) if d is not None and key in d)
            diagnostics.append(f"{label} skips the aberration correction on an undersampled path{stage}. "
                               f"The fit needs {wave.paraxial.MIN_FIT_RAYS} illuminated rays per path and one path "
                               f"has only {fewest}. Increase the ray count and check convergence.")
        elif key == "rank_deficient_fit":
            diagnostics.append(f"{label} skips the aberration correction on a path{stage}. The illuminated pupil "
                               "does not constrain a quadratic fit. Increase the ray count and check convergence.")
        else:
            diagnostics.append(f"{label} may be inaccurate{stage}. Clipping and mode mismatch occur on the same path, "
                               "so the cut can change the mode overlap. Check with coupling: {model: field} and "
                               "increase the ray count until the coupling stabilizes.")
    return diagnostics


def field_diagnostics(hits: dict[str, np.ndarray], res: TraceResult, detector: str, entry: dict) -> list[str]:
    """Warnings for the reported detector or selected beam, using its existing wave and fibre measurements."""
    diagnostics = fiber_diagnostics(detector, entry.get("fiber", {}))
    wave_out = entry.get("wave", {})
    if not wave_out:
        return diagnostics
    # Source indices in a selected packet still refer to the original launch order.
    sources = sorted(res.chief_ray_ids, key=res.chief_ray_ids.__getitem__)
    if "beamlet_phase_error_rad" in wave_out or wave_out.get("edge_coupling_error", 0) > EDGE_LIMIT:
        names = sorted(sources[i] for i in np.unique(hits["beam_source"]).tolist() if i >= 0)
    if "skipped" in wave_out:
        diagnostics.append(f"Field skipped at '{detector}' ({hits['power'].size} crossings). {wave_out['skipped']}.")
    if "coupling_error" in wave_out:
        diagnostics.append(f"Field coupling unavailable at '{detector}'. {wave_out['coupling_error']}")
    if "beamlet_phase_error_rad" in wave_out:
        if "rays_needed" in wave_out:
            diagnostics.append(
                f"The field at '{detector}' is blurred: its beamlets are too wide for how unevenly the optics bend "
                f"the light, a {wave_out['beamlet_phase_error_rad']:g} rad phase error. Give "
                f"{', '.join(repr(n) for n in names)} about 'rays: {wave_out['rays_needed']}', or put the detector "
                f"where the beam is less divergent.")
        else:
            # More rays would not help: the beamlets are as wide as the divergence of the beam here allows.
            diagnostics.append(
                f"The field at '{detector}' is blurred: its beamlets are too wide there for a beam this divergent, a "
                f"{wave_out['beamlet_phase_error_rad']:g} rad phase error, and more rays would not resolve it. "
                f"Make the beam less divergent where it meets '{detector}' (for light focused onto it: put the "
                f"focus on it, or focus more slowly), or move '{detector}' if the design may.")
    edge = wave_out.get("edge_coupling_error", 0)
    if edge > EDGE_LIMIT:
        what = (f"The field at '{detector}' is blurred where the beam was cut on its way (an aperture or an edge "
                f"that stops part of it): its beamlets are wide there, and "
                f"{100 * wave_out['edge_power_share']:.0f}% of the light that passed the cut is missing from their "
                f"field. The estimated field coupling error is {edge:.2g} for a matched beam. A mode mismatch "
                "can make it larger.")
        if "rays_needed" in wave_out and "beamlet_phase_error_rad" not in wave_out:
            diagnostics.append(f"{what} Give {', '.join(repr(n) for n in names)} about "
                               f"'rays: {wave_out['rays_needed']}', or let less of the beam be cut.")
        elif "rays_needed" not in wave_out:
            diagnostics.append(f"{what} More rays would not narrow these beamlets. Let less of the beam be cut.")
        else:
            diagnostics.append(what)
    if "path_opl_spread_mm" in wave_out:
        lengths = hits["beam_coherence_mm"]
        lined = (hits["beam_source"] >= 0) & np.isfinite(lengths)
        length = float(lengths[lined].min())
        names = [sources[i] for i in np.unique(hits["beam_source"][lined]).tolist()]
        diagnostics.append(
            f"The optical path of one beam at '{detector}' spreads by {wave_out['path_opl_spread_mm']:.3g} mm rms "
            f"across it, against a coherence length of {length:.3g} mm "
            f"({', '.join(repr(n) for n in names)}): port_power and visibility take each path as coherent "
            "within itself, which this spread breaks: the fringe they show is deeper than the light's. Narrow the "
            "linewidth, or put the detector square to the beam where the paths meet.")
    lost = wave_out.get("power_without_beamlet")
    if lost and wave_out.get("kinked_beamlets"):  # the message below is about the rest
        kink = hits["power"][hits["beam_kinked"]].sum() / hits["power"][hits["beam_source"] != -1].sum()
        lost -= float(kink)
        diagnostics.append(f"{wave_out['kinked_beamlets']} rays at '{detector}' ({100 * kink:.2g}% of its traced "
                           "light) have no beamlet: they pass a kink of the optics (an axicon's apex), where the "
                           "ray map has no derivative, so the field leaves them out. More rays shrink their share.")
    if lost and lost > 0.01 and not res.wave_neighbour_limited:
        diagnostics.append(f"{100 * lost:.1f}% of the traced light at '{detector}' has no beamlet: the rays next to "
                           "those rays took another path (cut at an aperture edge), so the field leaves them out.")
    if wave_out.get("degenerate_beamlets"):
        diagnostics.append(f"{wave_out['degenerate_beamlets']} rays at '{detector}' have no beamlet: their transfer "
                           "matrix is degenerate (they pass a caustic with their neighbouring rays), so the field "
                           "leaves them out. Moving the detector off the caustic avoids it.")
    return diagnostics


def _ray_sources(scene: Scene, res: TraceResult) -> np.ndarray:
    """For every ray id, the id of its source's first ray (sources launch contiguous blocks of ids)."""
    out = np.empty(res.rays_launched, dtype=np.int64)
    for src in scene.sources:
        first = res.chief_ray_ids[src.name]
        out[first:first + src.rays] = first
    return out


# Sample generated beams, but keep every explicitly specified launch. Bound segment storage
# for long lists by tracing them in batches.
REACH_RAYS = 19


def reached_by_trace(scene: Scene, res: TraceResult) -> dict[str, set[str]]:
    """The sources with positive power on each element, from a trace with full segments."""
    out: dict[str, set[str]] = {}
    surfaces = scene.traced_surfaces
    hit = (res.seg_surface >= 0) & (res.seg_surface < len(surfaces)) & (res.seg_power > 0)
    if not hit.any():
        return out
    names = {first: name for name, first in res.chief_ray_ids.items()}
    sources = _ray_sources(scene, res)[res.seg_ray[hit]]
    for key in np.unique(sources * len(surfaces) + res.seg_surface[hit]).tolist():
        source, surface = divmod(key, len(surfaces))
        out.setdefault(surfaces[surface].element, set()).add(names[source])
    return out


def light_reaches(scene: Scene) -> dict[str, set[str]]:
    """Trace without hardware to check the band of each part a source is aimed at. The first
    REACH_RAYS sample a generated beam. Explicit launch lists have no assumed order or symmetry."""
    from ..engine.trace import trace
    from .report import REACH_BATCH

    out: dict[str, set[str]] = {}

    def collect(sources):
        probe = replace(scene, sources=sources).without_couplings()
        res = trace(probe, wave=False, block=False, record_segments=True, ghost_order=0)
        for element, names in reached_by_trace(probe, res).items():
            out.setdefault(element, set()).update(names)

    # Keep scene-wide polarization when the source that enabled it is outside this batch.
    polarized = scene.polarized
    sampled = []
    for src in scene.sources:
        if src.given is None:
            sampled.append(replace(src, rays=min(src.rays, REACH_RAYS), polarization_given=polarized))
        else:
            for start in range(0, src.rays, REACH_BATCH):
                rows = src.given[start:start + REACH_BATCH]
                end = start + len(rows)
                aim = (replace(src.aim, coordinates=np.asarray(src.aim.coordinates)[start:end])
                       if src.aim is not None else None)
                bundle_rows = src.bundle_rows[start:end] if src.bundle_rows is not None else None
                collect([replace(src, given=rows, rays=len(rows), polarization_given=polarized,
                                 aim=aim, bundle_rows=bundle_rows)])
    if sampled:
        collect(sampled)
    return out


def _outside_spec(optical: dict, wavelength: float) -> bool:
    if lines := optical.get("coating_lines_nm"):
        return wavelength not in lines
    band = optical.get("wavelength_range_nm")
    return band is not None and not band[0] <= wavelength <= band[1]


def parts_to_check(scene: Scene) -> list:
    from ..parts import catalog

    # No diagnostic trace is needed when every source is in band.
    return [el for el in scene.elements if el.part and (optical := catalog.load_part(el.part).get("optical"))
            and any(_outside_spec(optical, src.wavelength_nm) for src in scene.sources)]


def wavelength_mismatches(scene: Scene, reached: dict[str, set[str]] | None = None) -> list[dict]:
    """Catalog optics used outside the band their coating (or glass) is specified for: one entry per element and
    source wavelength outside the part's optical.wavelength_range_nm, for the sources whose light meets the element
    (light_reaches, else `reached`): a mirror that turns one laser is not judged against another laser's colour.
    Line coatings match only the listed wavelengths. Unspecified optics are not judged."""
    from ..parts import catalog

    judged = parts_to_check(scene)
    if not judged:
        return []
    if reached is None:
        reached = light_reaches(scene)
    out = []
    for el in judged:
        assert el.part is not None
        optical = catalog.load_part(el.part)["optical"]
        if lines := optical.get("coating_lines_nm"):
            spec = {"coating_lines_nm": lines}
            label = "/".join(f"{x:g}" for x in lines)
        else:
            band = optical["wavelength_range_nm"]
            spec = {"range_nm": band}
            label = f"{band[0]:g}-{band[1]:g}"
        meets = reached.get(el.name, set())
        for src in scene.sources:
            if src.name in meets and _outside_spec(optical, src.wavelength_nm):
                coating = optical.get("coating")
                out.append({"element": el.name, "part": el.part, "source": src.name,
                            "wavelength_nm": src.wavelength_nm, **spec,
                            "message": f"'{el.name}' ({el.part}{f', {coating}' if coating else ''}) is specified for "
                                       f"{label} nm, but the light of source '{src.name}' at "
                                       f"{src.wavelength_nm:g} nm meets it. Use a part whose coating covers it."})
    return out


# A graded filter's profile against the beamlets that carry a source's field through it (graded_filter_beamlets):
# the narrowest beamlet the rays allow, over the length the profile changes over (its scale_mm), above which the field
# after it is reported as approximate. At this ratio a Gaussian beam's size after a gaussian profile reads about 1%
# high (tests/physics/geometric/test_apodizers.py).
PROFILE_BEAMLET_LIMIT = 0.15


def graded_filter_beamlets(scene: Scene, res: TraceResult, k: int) -> list[dict]:
    """For a graded filter (traced surface k with a transmission profile) and each source whose field is traced
    through it: the beam's 1/e^2 radius there (from its rays' power, second moment about their centroid), the
    narrowest beamlet its rays allow there (wave.OVERLAP times their launch spacing, scaled with the beam), the
    profile's scale (TransmissionProfile.scale_mm) and the rays for that ratio to reach PROFILE_BEAMLET_LIMIT.
    Each beamlet takes the transmission at its own ray, so a profile that changes across one is blurred by it.
    Empty where no segments were recorded."""
    s = scene.traced_surfaces[k]
    if s.profile is None or not len(res.seg_surface) or not len(res.seg_power):
        return []
    on = (res.seg_surface == k) & (res.seg_ray < res.rays_launched)
    if not on.any():
        return []
    frame = np.array(s.frame, dtype=float)
    local = (res.seg_end[on] - np.array(s.origin, dtype=float)) @ frame.T
    power = res.seg_power[on]
    source = _ray_sources(scene, res)[res.seg_ray[on]]
    scale = s.profile.scale_mm
    out = []
    for src in scene.sources:
        m = (source == res.chief_ray_ids[src.name]) & (power > 0)
        if not src.wave or not m.any():
            continue
        p, xy = power[m], local[m, :2]
        c = (p[:, None] * xy).sum(0) / p.sum()
        radius = math.sqrt(2 * float((p * ((xy - c) ** 2).sum(-1)).sum() / p.sum()))
        share = wave.OVERLAP * math.sqrt(math.pi / src.rays) * (wave.TRUNCATION if src.type == "gaussian" else 1.0)
        beamlet = share * radius
        ratio = beamlet / scale
        out.append({"source": src.name, "beam_radius_mm": radius, "beamlet_radius_mm": beamlet, "scale_mm": scale,
                    "ratio": ratio,
                    "rays_needed": math.ceil(src.rays * (ratio / PROFILE_BEAMLET_LIMIT) ** 2)})
    return out
