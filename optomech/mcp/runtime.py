"""Shared server, guide and scene input handling for MCP tools."""

from __future__ import annotations

import functools
from pathlib import Path

import yaml
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ..parts import catalog
from ..scene import (
    CAD_MISSING,
    CAD_MODULES,
    Scene,
    SceneError,
    check_rays,
    load_scene,
    scene_from_dict,
    set_rays,
)
from ..scene.yaml_input import load_yaml

_GUIDE = Path(__file__).parents[1] / "scene" / "SCENE.md"
# The guide's topics, after SCENE.md and in this order (SCENE.md, "The rest of the guide").
_GUIDE_TOPICS = ("materials", "prisms", "gratings", "acousto_optics", "polarization", "report", "sequential", "diffraction", "imaging",
                 "optimize", "aiming", "design", "folded", "notes")


def _guide_text() -> str:
    """The whole scene guide: SCENE.md, then each topic file of scene/guide/."""
    parts = [_GUIDE] + [_GUIDE.parent / "guide" / f"{name}.md" for name in _GUIDE_TOPICS]
    return "\n".join(p.read_text(encoding="utf-8") for p in parts)

INSTRUCTIONS = """\
OptoMech designs, simulates and optimizes free-space optical systems. Use trace_scene for non-sequential
3D ray tracing, Gaussian beams and polarization, including clipping by Thorlabs mounting hardware.
Use sequential_design to trace, optimize or image a prescription and export a bench scene.

How to work:
1. Read `scene_guide` for the scene format. Request a topic for details.
2. Find parts with `list_parts`. Follow next_offset until null, then use `get_part` for full details.
   Use real catalog parts for builds. Generic parts are generated and cannot be ordered.
3. Trace the YAML with `trace_scene`. Review diagnostics, including numerical limits. Verify optical targets
   at the detectors, using wave.port_power for interference and the requested fibre coupling model.
   Use `optimize_scene` for alignment and trace the solved scene again.
4. Check mechanical readiness separately. Review collisions and mechanics.collision_bodies.mode,
   mechanics.unmounted, assemblies and cages. Choose real holders for placeholders and account for sources.
   An empty diagnostics list alone cannot establish buildability. Report unresolved items explicitly.
5. Inspect `parts_list` for not_in_catalog, not_orderable, unpriced and assumptions before proposing a build.
   A priced_subtotal_usd can exclude required parts. A null total_cost_usd means the cost is unknown.
   `export_step` creates a CAD assembly and `view_scene` opens the live viewer.

For multi-field focus, request scene_guide(topic="design") for runnable native YAML and custom Python
examples. Use optimize_scene with targets for alignment or an objective and constraints for worst-field
blur. Check valid, feasible and converged separately. See scene_guide(topic="optimize") for the measures.
For a moving mirror and fixed pupil samples, request scene_guide(topic="aiming"). A ray can miss a
monitor and still reach the camera. Require coverage at each necessary plane. For exact ordered paths,
field and pupil IDs, repeated evaluations and custom objectives use the Python API in the design topic.
For shared variables across flex or tolerance cases, request scene_guide(topic="folded") for a runnable
Python PreparedDesignGroup example with pupil sampling, signed margins and physical sensor checks.
MCP accepts declarative scenes and does not execute Python callbacks.

Positions are where the optics are, not where the posts are: the engine places the mount stack and tells you if it does not fit.
Lens faces lose their Fresnel reflection (coated parts their coating's residual). To follow that reflected
light for up to two reflections, call `trace_scene` with `ghosts=2`. Each detector reports this light
separately under `ghosts`. The optimizer and other measurements ignore it.
Polarization is traced where the scene asks for it: give a source a `polarization` (`{linear_deg: 0}`,
`{circular: right}`, `{jones: [...]}`, or `unpolarized`), or use a `polarizer`, `waveplate`, `faraday_rotator` or a
beamsplitter with `polarizing: true`, or a mirror, beamsplitter or filter coated for s and p apart (`reflectance:
{s: ..., p: ...}`, `sp_phase_deg`) (see `scene_guide`, Polarization). Then each ray carries its Jones field: lens
faces pass s and p by their own Fresnel coefficients, total internal reflection gives its true phase, polarizers,
waveplates, Faraday rotators (not reciprocal: a double pass turns twice) and polarizing cubes act on it, and an
unpolarized source is traced as two incoherent copies. Each detector then has a `polarization` block (Stokes over
S0, degree of polarization, angle, ellipticity), which the optimizer can target (`stokes_s1`, `stokes_s2`,
`stokes_s3`, `dop`, `pol_angle_deg`) while it varies a `transmission_axis_deg`, `fast_axis_deg` or `rotation_deg`.
A scene without any of these is traced as unpolarized light (each face passes the mean of s and p): say so when a
result depends on polarization, or turn it on.
Ray spot sizes are geometric: a spot far below the diffraction limit means "diffraction limited", not that size.
For a laser or a single-mode fibre, use a `gaussian` source: its field is traced, so each detector's `wave` block gives
the estimated beam size, waist and M^2, a fibre face (`fiber: PART`, a catalog fibre, or `mode_field_diameter`) gives the coupling, and `beam_profile` draws it.
"""

server = MCPServer("optomech", instructions=INSTRUCTIONS)
_viewers: dict[int, tuple[str, bool]] = {}


def _tool(fn):
    """Register a tool. A mistake the caller can fix (a bad scene, an unknown part) is passed on with its
    message; the SDK hides the text of any other exception as a crash."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (SceneError, catalog.CatalogError, RuntimeError) as e:
            raise ToolError(str(e)) from None
        except ModuleNotFoundError as e:
            if e.name not in CAD_MODULES:
                raise
            raise ToolError(CAD_MISSING) from None

    return server.tool()(run)


def _user_path(value: str) -> Path:
    """Resolve home-directory notation consistently for tool inputs and outputs."""
    return Path(value).expanduser()


def _require_scene_input(scene_yaml: str | None, scene_path: str | None) -> None:
    if (scene_yaml is None) == (scene_path is None):
        raise SceneError("give exactly one of 'scene_yaml' (the scene as YAML text) or 'scene_path' (a scene file)")


def _scene(scene_yaml: str | None, scene_path: str | None) -> Scene:
    _require_scene_input(scene_yaml, scene_path)
    if scene_path is not None:
        return load_scene(_user_path(scene_path))
    assert scene_yaml is not None
    try:
        return scene_from_dict(load_yaml(scene_yaml))
    except yaml.YAMLError as e:
        raise SceneError(f"scene_yaml is not valid YAML: {e}") from None


def _traceable(scene_yaml: str | None, scene_path: str | None, rays: int | None, allow_large: bool) -> Scene:
    """The scene, with `rays` given to every source, refused where its rays would take too much memory to trace
    (check_rays) unless allow_large."""
    scene = _scene(scene_yaml, scene_path)
    if rays is not None:
        set_rays(scene, rays)
    check_rays(scene, allow_large)
    return scene


def _prescription(scene_yaml, scene_path, aiming=None, material_overrides=None):
    from ..scene import load_prescription, prescription_from_dict

    _require_scene_input(scene_yaml, scene_path)
    if scene_path is not None:
        path = _user_path(scene_path)
        return load_prescription(path, aiming=aiming if Path(path).suffix.lower() == ".json" else None,
                                 material_overrides=material_overrides)
    if material_overrides:
        raise SceneError("material overrides require Optiland JSON input")
    try:
        return prescription_from_dict(load_yaml(scene_yaml))
    except yaml.YAMLError as exc:
        raise SceneError(f"scene_yaml is not valid YAML: {exc}") from None
