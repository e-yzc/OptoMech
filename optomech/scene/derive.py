"""Copies of a built scene that differ from it only in where elements stand (`Nominal.copy`): the perturbed copies of
a tolerance analysis, built from the nominal Scene instead of from their data.

A copy's data is compared with the nominal's: every key but the elements' `position`, `axis`, `yaw_deg` and
`pitch_deg` must be the nominal's, of the same type and value (`_same`), else the copy is built from its data
(`scene_from_dict`). An element whose entry is the nominal's is the nominal's Element itself. A moved element is the
nominal's with a new pose, made by the builder's own functions on the copy's own numbers: `_vec` and `_axis` (which
check them as the builder does), `frame_from_axis`, `_turned` by the turn the builder applied (`Element.turn_deg`) and
`_offset` by each surface's offset along the axis (`Element.face_z`); every other field of each surface is the
nominal's own object. So each surface equals, float for float, what `scene_from_dict` builds from the copy's data.

What the builder checks that a pose cannot change is not checked again: the keys, names, materials and their
dispersion bands, spectra and fibre bands against the sources, a lens's thickness and outline, a waveplate's design
wavelength (each reads only what `_same` holds equal). What a pose can change runs on every copy: `_vec` and `_axis`
(the numbers and the direction) and `mechanics.validate` (a clamp holder's lens must stay level; a lens's held
thickness reads the distance between its faces). A copy that fails one raises SceneError, as its build would.

A copy names its Nominal (`Scene.nominal`), whose traced surfaces packing (engine/packing.py) may start from: the
packed rows, the index table and the spatial index's tree are shared there, each checked row by row."""

from __future__ import annotations

import copy
from typing import Any

from .build import scene_from_dict
from .model import Element, Scene, Surface
from .prism import place_face
from .values import SceneError, Vec, _axis, _offset, _turned, _vec, frame_from_axis

POSE_KEYS = frozenset({"position", "axis", "yaw_deg", "pitch_deg"})


def _same(a, b) -> bool:
    """Whether two pieces of scene data are the same: of one type, and equal (a float equal as a float; a nan never
    is, so a copy that holds one is built from its data)."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _clone(obj):
    """A shallow copy of a plain dataclass instance (no __post_init__, no slots): its fields are the original's
    objects."""
    out = object.__new__(type(obj))
    out.__dict__.update(obj.__dict__)
    return out


def reposed(el: Element, pos: Vec, axis: Vec) -> Element:
    """Place an element, including every face and edge, at an absolute pose."""
    frame = frame_from_axis(axis)
    if el.turn_deg is not None:
        frame = _turned(frame, el.turn_deg)
    new = _clone(el)
    new.position, new.axis = pos, axis
    new.surfaces = []
    for j, s in enumerate(el.surfaces):
        t = _clone(s)
        t.origin, t.frame = (pos if el.face_z is None else _offset(pos, axis, el.face_z[j])), frame
        if el.face_local is not None:
            t.origin, t.frame = place_face(pos, frame, *el.face_local[j])
        new.surfaces.append(t)
    if el.edge is not None:
        new.edge = _clone(el.edge)
        new.edge.origin, new.edge.frame = pos, frame
    return new


class Nominal:
    """A scene built from its data (scene_from_dict, as `scene`; a copy of the data is kept), from which copies that
    differ only in where elements stand are made (`copy`). `cache` belongs to packing (engine/packing.py)."""

    def __init__(self, data: dict, *, installed: bool = False):
        self.data = copy.deepcopy(data)
        self.scene = scene_from_dict(self.data)
        self.installed = installed
        self.surfaces: list[Surface] = self.scene.traced_surfaces
        self.cache: dict[Any, Any] = {}
        self._placement_free: dict[str, bool] = {}

    def _pose_alone(self, i: int) -> bool:
        """Whether element i's pose comes from its entry alone: its catalog part (merged under the entry by the
        builder) gives none of the pose keys."""
        el = self.scene.elements[i]
        if el.adjustment or el.fiber_port:
            # Recompute the pivot, post engagement and all adjustment limits.
            return False
        if el.name not in self._placement_free:
            free = True
            if el.part is not None:
                from ..parts import catalog

                free = not (POSE_KEYS & set(catalog.element_params(el.part)))
            self._placement_free[el.name] = free
        return self._placement_free[el.name]

    def moved(self, data: dict) -> list[int] | None:
        """The indices of the elements data moves, or None where it differs from the nominal's data in anything but
        poses (or has an optimize block): such a copy is built from its data."""
        base = self.data
        if self.scene.cages:  # moving one member can invalidate a shared support
            return None
        if not isinstance(data, dict) or data.keys() != base.keys() or data.get("optimize") is not None:
            return None
        if not all(_same(v, base[k]) for k, v in data.items() if k != "elements"):
            return None
        els, nom = data.get("elements"), base.get("elements")
        if not isinstance(els, list) or not isinstance(nom, list) or len(els) != len(nom) \
                or len(nom) != len(self.scene.elements):
            return None
        out = []
        for i, (a, b) in enumerate(zip(els, nom)):
            if _same(a, b):
                continue
            if not isinstance(a, dict) or a.get("name") != b.get("name"):
                return None
            rest = a.keys() - POSE_KEYS
            if rest != b.keys() - POSE_KEYS or not all(_same(a[k], b[k]) for k in rest):
                return None
            if not self._pose_alone(i):
                return None
            out.append(i)
        return out

    def copy(self, data: dict) -> Scene:
        """Rebuild the optical trial. Installed supports follow only their adjusters."""
        if not self.installed:
            return self._copy(data)
        from ..mechanics.articulation import hardware_reference

        for key in ("obstacles", "cages"):
            if not _same(data.get(key), self.data.get(key)):
                raise SceneError(f"An installed trial cannot reposition fixed {key}")
        if self.scene.cages:
            # The jaws were fitted to the nominal optics. Validate optical
            # errors separately so one displaced member cannot move the cage.
            scene = scene_from_dict({k: v for k, v in data.items() if k != "cages"}, _installation=self.scene)
            members = {name for group in self.scene.cages.values() for name in group}
            for fixed, trial in zip(self.data["elements"], data["elements"]):
                if fixed["name"] in members:
                    fields = fixed.keys() | trial.keys()
                    if any(not _same(fixed.get(k), trial.get(k)) for k in fields - POSE_KEYS):
                        raise SceneError("Only optical pose errors are supported on an installed cage member")
            scene.cages, scene.cage_centers = self.scene.cages, self.scene.cage_centers
        else:
            scene = self._copy(data)
        scene.hardware_reference = hardware_reference(self.scene, scene)
        return scene

    def _copy(self, data: dict) -> Scene:
        """The scene of `data`, equal to scene_from_dict(data) in every number: made from the nominal where it differs
        from the nominal's data only in poses (see the module), else built from it. Raises SceneError where the copy
        is not buildable."""
        moved = self.moved(data)
        if moved is None:
            return scene_from_dict(data, _installation=self.scene if self.installed else None)
        nom = self.scene
        elements: list[Element] = list(nom.elements)
        for i in moved:
            spec, el = data["elements"][i], nom.elements[i]
            who = f"element '{spec['name']}'"
            pos, axis = _vec(spec, "position", who), _axis(spec, who)
            elements[i] = reposed(el, pos, axis)
        scene = Scene(name=nom.name, sources=[_clone(s) for s in nom.sources], elements=elements,
                      table=data.get("table"), obstacles=list(nom.obstacles), ghost_order=nom.ghost_order,
                      min_child_power=nom.min_child_power, coupling_model=nom.coupling_model, nominal=self,
                      physical_field=nom.physical_field, has_thermal=nom.has_thermal)
        from .. import mechanics

        mechanics.validate(scene)
        return scene


__all__ = ["POSE_KEYS", "Nominal", "_clone", "_same"]
