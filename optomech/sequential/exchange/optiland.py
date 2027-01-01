"""Optiland 0.7.1 Optic.to_dict schema. No imports or file lookups from serialized data."""

from __future__ import annotations

import math

from ...scene.values import SceneError
from .materials import export_material, import_material
from .model import Face, System


def _meridian_radius(value: float) -> float:
    # Optiland treats both zero and infinity as a flat meridian.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SceneError("expected a numeric biconic radius")
    return value if value else math.inf


def to_optiland(system: System) -> dict:
    if any(s.coordinate_break and s.comment for s in system.surfaces):
        raise SceneError("Optiland cannot preserve coordinate break comments")
    if not system.entrance_pupil_mm or not any(s.stop for s in system.surfaces):
        raise SceneError("Optiland export needs entrance_pupil_mm and a stop")
    rows: list[dict] = []
    z = 0.0
    for i, face in enumerate(system.absolute_faces()):
        if (face.coating and face.coating.upper() != "FRESNEL") or (
            not i and (face.semi_diameter or face.material or face.coating or face.transmittance is not None)
        ):
            raise SceneError(f"surface {i}: cannot map coating, object aperture or immersion")
        rx, ry, rz = map(math.radians, face.tilt_deg)
        cs = dict(
            x=face.decenter_mm[0],
            y=face.decenter_mm[1],
            z=z if i else -face.thickness,
            rx=rx,
            ry=ry,
            rz=rz,
            reference_cs=None,
        )
        kind = "Plane" if math.isinf(face.radius) and not face.conic else "StandardGeometry"
        geometry = dict(type=kind, cs=cs, radius=face.radius, conic=face.conic)
        if face.radius_y is not None:
            geometry = dict(
                type="BiconicGeometry", cs=cs, radius_x=face.radius, radius_y=face.radius_y,
                conic_x=face.conic, conic_y=face.conic_y,
            )
        if face.asphere or face.a2:
            geometry.update(type="EvenAsphere", coefficients=[face.a2, *face.asphere])
        material: dict = (
            export_material(face.material)
            if isinstance(face.material, str)
            else dict(type="IdealMaterial", index=face.material or 1.0, absorp=0.0)
        )
        if face.abbe is not None:
            material = dict(type="AbbeMaterial", index=face.material, abbe=face.abbe, model="buchdahl")
        if face.mirror:
            material = rows[-1]["material_post"].copy()
        material["propagation_model"] = {"class": "HomogeneousPropagation"}
        row: dict = dict(
            type="ObjectSurface" if not i else "Surface",
            geometry=geometry,
            comment=face.comment,
            material_post=material,
        )
        if i:
            aperture = None
            if face.spider_vanes:
                if face.semi_diameter:
                    raise SceneError(f"surface {i}: Optiland spider has no outer radius, use separate aperture rows")
                aperture = dict(
                    type="SpiderAperture", width=face.spider_width, num_arms=face.spider_vanes,
                    offset_x=face.spider_offset_mm[0], offset_y=face.spider_offset_mm[1],
                )
            elif face.semi_diameter:
                aperture = dict(type="RadialAperture", r_min=face.inner_radius, r_max=face.semi_diameter)
            coating = None
            if face.transmittance is not None:
                coating = dict(type="SimpleCoating", transmittance=face.transmittance, reflectance=face.reflectance)
            elif face.coating:
                coating = dict(type="FresnelCoating", material_pre=rows[-1]["material_post"], material_post=material)
            row.update(
                thickness=face.thickness,
                is_stop=face.stop,
                aperture=aperture,
                interaction_model=dict(
                    type="RefractiveReflectiveModel", is_reflective=face.mirror, coating=coating, bsdf=None
                ),
            )
            z += face.thickness
        rows.append(row)
    fields = [dict(x=x, y=y, vx=0.0, vy=0.0, weight=w) for (x, y), w in zip(system.fields_deg, system.field_weights)]
    waves = [
        dict(value=v / 1000, unit="um", weight=w, is_primary=i == system.primary)
        for i, (v, w) in enumerate(zip(system.wavelengths_nm, system.wavelength_weights), 1)
    ]
    return dict(
        version=1.0,
        name=system.name,
        aperture=(dict(type="imageFNO", value=system.image_fno) if system.image_fno is not None
                  else dict(type="EPD", value=system.entrance_pupil_mm)),
        optomech_aiming=dict(mode=system.aiming, reference=system.aiming_reference),
        fields=dict(fields=fields, telecentric=False, field_definition=dict(field_type="AngleField")),
        wavelengths=dict(wavelengths=waves, polarization="ignore"),
        surface_group=dict(surfaces=rows),
        apodization=None,
        pickups=[],
        solves=dict(solves=[]),
    )


def from_optiland(
    data: dict, *, aiming: str | None = None, warnings: list[str] | None = None,
    material_overrides: dict[str, str] | None = None,
) -> System:
    """Read fixed geometry. Material overrides map original names to local dispersion models."""
    fields = data["fields"]
    waves = data["wavelengths"]["wavelengths"]
    aperture = data["aperture"]
    messages: list[str] = []
    errors = []
    overrides = material_overrides or {}
    used: set[str] = set()
    if (
        data.get("version") != 1
        or aperture["type"] not in ("EPD", "imageFNO")
        or fields.get("telecentric")
        or fields["field_definition"]["field_type"] != "AngleField"
        or any(f.get("vx") or f.get("vy") for f in fields["fields"])
        or data["wavelengths"].get("polarization", "ignore") != "ignore"
        or data.get("pickups")
        or data.get("solves", {}).get("solves")
        or data.get("apodization")
        or data.get("sequences")
    ):
        raise SceneError("expected Optiland v1 EPD or imageFNO system with angular fields and fixed surfaces")
    faces = []
    rows = data["surface_group"]["surfaces"]
    for i, row in enumerate(rows):
        g = row["geometry"]
        cs = g["cs"]
        m = row["material_post"]
        ap = row.get("aperture") or {}
        spider = ap.get("type") == "SpiderAperture"
        biconic = g["type"] == "BiconicGeometry"
        if spider and not ap["num_arms"]:
            raise SceneError(f"surface {i}: a spider requires at least one arm")
        interaction = row.get("interaction_model", {})
        coeff = g.get("coefficients", [])
        if (
            row["type"] != ("Surface" if i else "ObjectSurface")
            or g["type"] not in ("Plane", "StandardGeometry", "EvenAsphere", "BiconicGeometry")
            or cs.get("reference_cs") is not None
            or (not i and any(cs.get(key) for key in ("x", "y", "rx", "ry", "rz")))
            or (ap and ap["type"] not in ("RadialAperture", "SpiderAperture"))
            or interaction.get("type", "RefractiveReflectiveModel") != "RefractiveReflectiveModel"
            or interaction.get("bsdf")
            or (interaction.get("coating") or {}).get("type") not in (None, "SimpleCoating", "FresnelCoating")
            or m["type"] not in ("IdealMaterial", "Material", "AbbeMaterial")
            or (m["type"] == "AbbeMaterial" and m.get("model") != "buchdahl")
            or m.get("absorp")
            or m.get("propagation_model", {}).get("class", "HomogeneousPropagation") != "HomogeneousPropagation"
        ):
            raise SceneError(f"surface {i}: unsupported Optiland geometry, interaction, aperture or medium")
        material = m["name"] if m["type"] == "Material" else (None if m["index"] == 1 else m["index"])
        coating = interaction.get("coating") or {}
        if coating.get("type") == "SimpleCoating" and any(
            coating.get(k) is None for k in ("transmittance", "reflectance")
        ):
            raise SceneError("Optiland SimpleCoating requires both transmittance and reflectance")
        mirror = interaction.get("is_reflective", False)
        if mirror:
            material = None
        elif m["type"] == "Material":
            if material in overrides:
                used.add(material)
            try:
                material = import_material(m, overrides.get(m["name"]), messages)
            except SceneError as exc:
                errors.append(f"surface {i}: {exc}")
        thickness = row["thickness"] if i else rows[1]["geometry"]["cs"]["z"] - cs["z"]
        if (
            i
            and i + 1 < len(rows)
            and not math.isclose(cs["z"] + thickness, rows[i + 1]["geometry"]["cs"]["z"], abs_tol=1e-9)
        ):
            raise SceneError(f"surface {i}: thickness and vertex positions disagree")
        faces.append(
            Face(
                _meridian_radius(g["radius_x"]) if biconic else g["radius"],
                thickness,
                material,
                ap["r_max"] if ap and not spider else None,
                row.get("is_stop", False),
                g.get("conic_x" if biconic else "conic", 0.0),
                coeff[1:],
                row.get("comment") or "",
                a2=coeff[0] if coeff else 0.0,
                radius_y=_meridian_radius(g["radius_y"]) if biconic else None,
                conic_y=g.get("conic_y", 0.0) if biconic else 0.0,
                inner_radius=ap.get("r_min", 0.0) if not spider else 0.0,
                spider_vanes=ap["num_arms"] if spider else 0,
                spider_width=ap["width"] if spider else 0.0,
                spider_offset_mm=[ap.get("offset_x", 0.0), ap.get("offset_y", 0.0)] if spider else [0.0, 0.0],
                abbe=m["abbe"] if not mirror and m["type"] == "AbbeMaterial" else None,
                mirror=mirror,
                coating="FRESNEL" if coating.get("type") == "FresnelCoating" else "",
                transmittance=coating.get("transmittance"),
                reflectance=coating.get("reflectance"),
                decenter_mm=[cs.get("x", 0.0), cs.get("y", 0.0)],
                tilt_deg=[math.degrees(cs.get(k, 0.0)) for k in ("rx", "ry", "rz")],
            )
        )
    if unused := overrides.keys() - used:
        errors.append(f"unused material overrides: {sorted(unused)}")
    if errors:
        raise SceneError(" / ".join(errors))
    (primary,) = [i for i, w in enumerate(waves, 1) if w["is_primary"]]
    angles = [[f["x"], f["y"]] for f in fields["fields"]]
    saved = data.get("optomech_aiming", {})
    wide = any(math.hypot(x, y) >= 30 for x, y in angles)
    if aiming is None and "mode" not in saved and wide:
        messages.append("Optiland JSON omits aiming at a field of at least 30 degrees. "
                        "Defaulting to paraxial. Verify the original strategy or pass --aiming iterative.")
    implicit = any(s.stop and s.semi_diameter is None for s in faces)
    mode = saved.get("mode", "paraxial") if aiming is None else aiming
    reference = saved.get("reference", "marginal" if implicit or wide or mode == "iterative" else "stop")
    messages = list(dict.fromkeys(messages))
    if warnings is not None:
        warnings.extend(messages)
    fno = aperture["type"] == "imageFNO"
    if type(aperture["value"]) not in (float, int):
        raise SceneError("expected numeric EPD or imageFNO")
    return System(
        data.get("name") or "Optiland",
        None if fno else aperture["value"],
        [w["value"] * {"um": 1000, "nm": 1}[w["unit"]] for w in waves],
        faces,
        primary,
        [w["weight"] for w in waves],
        angles,
        [f["weight"] for f in fields["fields"]],
        aiming=mode,
        image_fno=aperture["value"] if fno else None,
        aiming_reference=reference,
        import_warnings=messages,
    )
