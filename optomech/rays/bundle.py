"""Validated NumPy input for geometric ray launches."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ..scene.values import NUMBER_MAX, SceneError

if TYPE_CHECKING:
    from ..scene.model import Source


def _real(value: ArrayLike, name: str) -> np.ndarray:
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise SceneError(f"RayBundle {name} must have a regular array shape") from error
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise SceneError(f"RayBundle {name} must contain finite real numbers")
    result = np.array(array, dtype=float, copy=True)
    if not np.isfinite(result).all():
        raise SceneError(f"RayBundle {name} is outside float64 range")
    return result


def _vector(value: ArrayLike, name: str, n: int) -> np.ndarray:
    array = _real(value, name)
    if array.ndim == 0:
        return np.full(n, array.item())
    if array.shape != (n,):
        raise SceneError(f"RayBundle {name} must be a scalar or have shape ({n},)")
    return array


def _ids(value, name: str, n: int, default) -> np.ndarray:
    if value is None:
        value = default
    if isinstance(value, (str, bytes)) or isinstance(value, np.ndarray) and value.ndim != 1:
        raise SceneError(f"RayBundle {name} must be a sequence of {n} hashable IDs")
    try:
        values = list(value)
        if len(values) != n:
            raise ValueError
        for key in values:
            hash(key)
            if key != key:
                raise ValueError
    except (TypeError, ValueError) as error:
        raise SceneError(f"RayBundle {name} must be a sequence of {n} hashable IDs") from error
    array = np.empty(n, dtype=object)
    array[:] = values
    return array


@dataclass(frozen=True, init=False, eq=False)
class RayBundle:
    """Immutable-by-contract geometric launches with one row per sample.

    Origins are world XYZ in mm, directions are world unit vectors after
    normalization. Both require shape (n, 3). Wavelength (nm) and relative
    weight broadcast from a scalar or take shape (n,). Weights are positive.
    Ray IDs must be unique within the bundle. Field and pupil IDs may repeat
    and need not be consecutive. Supply one True chief per field or omit the
    mask to use the first row of each field. Inputs are copied and exposed as
    read-only arrays. Use immutable values as IDs.
    """

    origins: np.ndarray
    directions: np.ndarray
    wavelength_nm: np.ndarray
    weights: np.ndarray
    ray_ids: np.ndarray
    field_ids: np.ndarray
    pupil_ids: np.ndarray
    chief: np.ndarray

    @classmethod
    def from_grid(cls, origins: ArrayLike, directions: ArrayLike, wavelength_nm: ArrayLike,
                  weights: ArrayLike = 1.0, *, field_ids=None, pupil_ids=None,
                  chief: ArrayLike | None = None) -> RayBundle:
        """Pack (fields, pupils, 3) arrays in field-major order. Row zero in each pupil grid is chief by default.

        Supply a label per field and per pupil. Wavelengths and weights broadcast to (fields, pupils).
        A single origin per field may be given as (fields, 1, 3).
        """
        rays = np.asarray(directions)
        if rays.ndim != 3 or rays.shape[2] != 3 or not rays.size:
            raise SceneError("RayBundle grid directions need shape (fields, pupils, 3)")
        fields, pupils = rays.shape[:2]
        starts = np.asarray(origins)
        if starts.shape not in (rays.shape, (fields, 1, 3)):
            raise SceneError("RayBundle grid origins need shape (fields, pupils, 3) or (fields, 1, 3)")
        field = _ids(field_ids, "field_ids", fields, range(fields))
        pupil = _ids(pupil_ids, "pupil_ids", pupils, range(pupils))
        if len(set(field)) != fields or len(set(pupil)) != pupils:
            raise SceneError("RayBundle grid labels must be unique along each axis")

        def column(values):
            try:
                return np.broadcast_to(values, (fields, pupils)).ravel()
            except ValueError as exc:
                raise SceneError("RayBundle grid values must broadcast to (fields, pupils)") from exc

        return cls(np.broadcast_to(starts, rays.shape).reshape(-1, 3), rays.reshape(-1, 3),
                   column(wavelength_nm), column(weights), field_ids=np.repeat(field, pupils),
                   pupil_ids=np.tile(pupil, fields), chief=None if chief is None else column(chief))

    def __init__(self, origins: ArrayLike, directions: ArrayLike, wavelength_nm: ArrayLike, weights: ArrayLike = 1.0,
                 *, ray_ids=None, field_ids=None, pupil_ids=None, chief: ArrayLike | None = None) -> None:
        pos = _real(origins, "origins")
        direction = _real(directions, "directions")
        if pos.ndim != 2 or pos.shape[1] != 3 or not len(pos) or direction.shape != pos.shape:
            raise SceneError("RayBundle origins and directions must both have shape (n, 3) for n positive")
        if (np.abs(pos) > NUMBER_MAX).any():
            raise SceneError(f"RayBundle origins must lie within ±{NUMBER_MAX:g} mm")
        scale = np.max(np.abs(direction), axis=1)
        if (scale == 0).any():
            raise SceneError("RayBundle directions must be nonzero")
        direction /= scale[:, None]
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        n = len(pos)
        wl = _vector(wavelength_nm, "wavelength_nm", n)
        if ((wl <= 0) | (wl > NUMBER_MAX)).any():
            raise SceneError(f"RayBundle wavelength_nm must be positive and no greater than {NUMBER_MAX:g} nm")
        weight = _vector(weights, "weights", n)
        if (weight <= 0).any():
            raise SceneError("RayBundle weights must be positive")
        ray = _ids(ray_ids, "ray_ids", n, range(n))
        if len(set(ray)) != n:
            raise SceneError("RayBundle ray_ids must be unique")
        fields = _ids(field_ids, "field_ids", n, [0] * n)
        pupil = _ids(pupil_ids, "pupil_ids", n, range(n))
        if chief is None:
            first: dict = {}
            for i, key in enumerate(fields):
                first.setdefault(key, i)
            chiefs = np.zeros(n, dtype=bool)
            chiefs[list(first.values())] = True
        else:
            try:
                chiefs = np.array(chief, copy=True)
            except (TypeError, ValueError) as error:
                raise SceneError(f"RayBundle chief must be a boolean mask with shape ({n},)") from error
            if chiefs.shape != (n,) or chiefs.dtype.kind != "b":
                raise SceneError(f"RayBundle chief must be a boolean mask with shape ({n},)")
            keys = set(fields[chiefs])
            if len(keys) != chiefs.sum() or keys != set(fields):
                raise SceneError("RayBundle chief must mark exactly one sample per field")
        for name, value in zip(self.__dataclass_fields__, (pos, direction, wl, weight, ray, fields, pupil, chiefs),
                               strict=True):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    def __deepcopy__(self, memo: dict) -> RayBundle:
        return self

    def to_sources(self, name: str, *, power: float = 1.0, medium: str | float | None = None) -> list[Source]:
        """Make the validated source records. A distinct wavelength has its own engine source.

        The first wavelength keeps `name`, later wavelengths use `name@2`,
        `name@3`, etc. Named queries use the common `name` for every launch.
        """
        from ..scene.build import GIVEN_RAYS_MAX, _build_source

        n = len(self.origins)
        if n > GIVEN_RAYS_MAX:
            raise SceneError(f"RayBundle has {n} rays; at most {GIVEN_RAYS_MAX}")
        spec = {"name": name, "type": "rays", "position": (0.0, 0.0, 0.0), "axis": (0.0, 0.0, 1.0),
                "wavelength_nm": float(self.wavelength_nm[0]), "power": power, "launch": [{"direction": [0, 0, 1]}]}
        if medium is not None:
            spec["medium"] = medium
        template = _build_source(spec)
        # Group once in stable input order at each wavelength. The original row numbers are carried separately.
        colours, first, inverse = np.unique(self.wavelength_nm, return_index=True, return_inverse=True)
        inverse = inverse.ravel()
        order = np.argsort(inverse, kind="stable")
        bounds = np.searchsorted(inverse[order], np.arange(len(colours) + 1))
        w = self.weights / self.weights.max()
        if (w == 0).any():
            raise SceneError("RayBundle weights span too large a range for float64 power fractions")
        total = w.sum()
        sources = []
        for i, key in enumerate(np.argsort(first)):
            rows = order[bounds[key]:bounds[key + 1]].copy()
            given = np.column_stack((self.origins[rows], self.directions[rows], w[rows] / w[rows].sum()))
            given.setflags(write=False)
            rows.setflags(write=False)
            src_power = template.power * (w[rows].sum() / total)
            if (src_power * given[:, 6] == 0).any():
                raise SceneError("RayBundle ray has power below float64 range")
            sources.append(replace(template, name=name if i == 0 else f"{name}@{i + 1}", given=given,
                                   power=float(src_power), wavelength_nm=float(colours[key]), rays=len(rows),
                                   bundle=self, bundle_name=name, bundle_rows=rows))
        return sources


def aimed_grid(name: str, origins: ArrayLike, target: str, pupil_xy: ArrayLike, wavelength_nm: ArrayLike,
               *, via: tuple[str, ...] = (), weights: ArrayLike = 1.0, field_ids=None, pupil_ids=None,
               chief: ArrayLike | None = None) -> dict:
    """Make a source mapping for every field origin (F, 3) and target-plane sample (P, 2), in mm.

    Use the returned mapping directly in sources. The first pupil row is chief by default.
    Directions are solved at each placement, including after a mirror moves.
    """
    from ..scene.aiming import PupilAim

    starts = _real(origins, "origins")
    xy = _real(pupil_xy, "pupil_xy")
    if starts.ndim != 2 or starts.shape[1] != 3 or not len(starts):
        raise SceneError("aimed_grid origins need shape (fields, 3)")
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy):
        raise SceneError("aimed_grid pupil_xy needs shape (pupils, 2)")
    aim = PupilAim(target, np.tile(xy, (len(starts), 1)), via=via)
    # The engine replaces the bundle's direction column when it resolves the aim.
    directions = np.broadcast_to([0., 0., 1.], (len(starts), len(xy), 3))
    bundle = RayBundle.from_grid(starts[:, None, :], directions, wavelength_nm, weights,
                                 field_ids=field_ids, pupil_ids=pupil_ids, chief=chief)
    return {"name": name, "bundle": bundle, "aim": aim}


def expand_sources(spec: dict) -> list[Source]:
    """Build a Python-only scene source mapping containing a RayBundle."""
    from ..scene.aiming import PupilAim
    from ..scene.values import _check_keys

    _check_keys(spec, {"name", "bundle", "power", "medium", "aim"}, {"name", "bundle"}, "ray bundle source")
    bundle = spec["bundle"]
    if not isinstance(bundle, RayBundle):
        raise SceneError("source 'bundle' must be a Python RayBundle")
    sources = bundle.to_sources(spec["name"], power=spec.get("power", 1.0), medium=spec.get("medium"))
    if "aim" in spec:
        aim = spec["aim"]
        if not isinstance(aim, PupilAim) or len(np.asarray(aim.coordinates)) != len(bundle.origins):
            raise SceneError("ray bundle source 'aim' must be a Python PupilAim with one coordinate per bundle row")
        for source in sources:
            source.aim = replace(aim, coordinates=np.asarray(aim.coordinates)[source.bundle_rows])
    return sources
