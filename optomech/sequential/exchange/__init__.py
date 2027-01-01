"""Convert fixed sequential systems between OptoMech, Zemax, CODE V and Optiland."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import yaml

from ...scene.sequential import prescription_from_dict
from ...scene.values import SceneError
from ...scene.yaml_input import load_yaml
from ..design import prescription_data
from .materials import dispersion_report
from .model import Face, System
from .optiland import from_optiland, to_optiland
from .vendor import read_vendor, write_vendor

__all__ = ["ConversionError", "Face", "System", "convert", "read_system", "system_from_dict", "from_optiland", "to_optiland"]


class ConversionError(SceneError):
    """A rejected transfer, including the same diagnostic records as a successful conversion."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def system_from_dict(data: dict) -> System:
    """Load surface-table YAML data without mutating or aliasing caller-owned values."""
    try:
        values = deepcopy(data)
        if values.pop("kind", None) != "sequential-surfaces":
            raise SceneError("expected kind: sequential-surfaces")
        if "tolerancing" in values and not isinstance(values["tolerancing"], dict):
            raise SceneError("expected tolerancing mapping")
        values["surfaces"] = [Face(**s) for s in values["surfaces"]]
        if "image_fno" in values:
            values.setdefault("entrance_pupil_mm", None)
        return System(**values)
    except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError) as exc:
        raise SceneError(f"invalid sequential system: {exc}") from None


def read_system(
    path: Path, warnings: list[str], *, aiming: str | None = None, material_overrides: dict[str, str] | None = None,
) -> System:
    if path.suffix.lower() != ".json":
        if material_overrides:
            raise SceneError("material overrides require Optiland JSON input")
        result = _read(path, warnings)
        return result if aiming is None else replace(result, aiming=aiming)
    return _read(path, warnings, aiming, material_overrides)


def _read(path: Path, warnings: list[str], aiming=None, material_overrides=None, *, metadata=None) -> System:
    try:
        suffix = path.suffix.lower()
        if suffix in (".zmx", ".zar", ".seq"):
            return read_vendor(path, warnings)
        if suffix == ".json":
            return from_optiland(json.loads(path.read_text(encoding="utf-8")), aiming=aiming,
                                 warnings=warnings, material_overrides=material_overrides)
        if suffix not in (".yaml", ".yml"):
            raise SceneError("expected .yaml, .zmx, .zar, .seq or Optiland .json")
        text = path.read_text(encoding="utf-8-sig")
        data = load_yaml(text)
        if "elements" in data or "sources" in data:
            raise SceneError("bench input requires selecting an optical path first. Supply a sequential prescription")
        if "tolerancing" in data:
            from ...tolerancing import ToleranceStudy

            if not isinstance(data["tolerancing"], dict):
                raise SceneError("expected tolerancing mapping")
            try:
                ToleranceStudy(text)
            except (ValueError, RuntimeError) as exc:
                raise SceneError(f"invalid tolerancing study: {exc}") from None
            if metadata is None and data.get("kind") != "sequential-surfaces":
                warnings.append("tolerancing study omitted from fixed system")
        if metadata is not None:
            metadata.update(data)
        if data.get("kind") == "sequential-surfaces":
            return system_from_dict(data)
        spec = prescription_from_dict(data)
        if isinstance(spec, System):
            return spec
        if spec.optimize and metadata is None:
            warnings.append("exporting fixed geometry without the OptoMech optimization plan")
        return System.from_native(spec)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        ArithmeticError,
        yaml.YAMLError,
    ) as exc:
        raise SceneError(f"cannot read {path}: {exc}") from None


def convert(
    source: str | Path, output: str | Path, *, native: bool = False, strict: bool = False,
    aiming: str | None = None, material_overrides: dict[str, str] | None = None,
) -> dict:
    warnings: list[str] = []
    metadata: dict = {}
    if Path(source).suffix.lower() in (".yaml", ".yml") and not material_overrides:
        system = _read(Path(source), warnings, metadata=metadata)
        if aiming is not None:
            system = replace(system, aiming=aiming)
    else:
        system = read_system(Path(source), warnings, aiming=aiming, material_overrides=material_overrides)
    diagnostics: list[dict] = []

    def record(prop, disposition, original, exported, reason="", action=""):
        diagnostics.append(dict(property=prop, disposition=disposition, source_value=original,
                                exported_value=exported, reason=reason, required_action=action))
        if disposition != "preserved":
            warnings.append(reason)

    for message in warnings:
        diagnostics.append(dict(property="import", disposition="approximated", source_value=None,
                                exported_value=None, reason=message, required_action="Review import settings"))
    dispersion = dispersion_report(system)
    image_fno = system.image_fno
    mode = system.aiming
    reference = system.aiming_reference
    path = Path(output)
    suffix = path.suffix.lower()
    if suffix in (".seq", ".json"):
        comments = {f"S{i}": face.comment for i, face in enumerate(system.surfaces)
                    if face.coordinate_break and face.comment}
        if comments:
            record("coordinate_break_comments", "omitted", comments, None,
                   "folding coordinate breaks omits comments on " + ", ".join(comments),
                   "Keep the annotated surface YAML or ZMX file")
            system = replace(system, surfaces=[
                replace(face, comment="") if face.coordinate_break else face for face in system.surfaces
            ])
    order = list(range(len(system.wavelengths_nm)))
    if suffix == ".seq":
        order.sort(key=system.wavelengths_nm.__getitem__, reverse=True)
    for key in ("fields_deg", "field_weights", "wavelengths_nm", "wavelength_weights"):
        value = getattr(system, key)
        exported = [value[i] for i in order] if key.startswith("wavelength") else value
        record(key, "preserved", value, exported)
    record("primary", "preserved", system.primary, order.index(system.primary - 1) + 1)
    if native and suffix not in (".yaml", ".yml"):
        raise SceneError("--native requires YAML output")
    yaml_output = suffix in (".yaml", ".yml")
    same_schema = yaml_output and bool(metadata) and native == (metadata.get("kind") == "sequential")
    if metadata.get("import_warnings"):
        messages = metadata["import_warnings"]
        if same_schema:
            record("import_warnings", "preserved", messages, messages)
        else:
            record("import_warnings", "omitted", messages, None, "Prior import warnings: " + " / ".join(messages),
                   "Review the original import and resolve its warnings")
    study = metadata.get("tolerancing")
    if study is not None:
        if same_schema:
            record("tolerancing", "preserved", study, study)
        else:
            record("tolerancing", "omitted", study, None,
                   "omitting tolerancing study. Recreate errors, compensators and requirements in the destination",
                   "Recreate errors, compensators and requirements")
    plan = metadata.get("optimize", system.optimize)
    if plan is not None:
        if same_schema or (yaml_output and not native and system.optimize is not None):
            record("optimize", "preserved", plan, plan)
        else:
            record("optimize", "omitted", plan, None, "exporting fixed geometry without the OptoMech optimization plan",
                   "Recreate variables, objectives and constraints")
    if native or not yaml_output:
        if system.aiming != "paraxial":
            if suffix == ".json":
                settings = dict(mode=mode, reference=system.aiming_reference)
                record("aiming", "preserved", settings, settings, "Stored in optomech_aiming metadata",
                       "Verify iterative aiming separately in Optiland")
                record("destination_aiming", "omitted", mode, None,
                       "configure iterative aiming separately in the destination program",
                       "Check Optiland's active aiming strategy after import")
            else:
                record("aiming", "omitted", mode, None, "configure iterative aiming separately in the destination program",
                       "Enable iterative aiming with the source reference")
        system = replace(system, optimize=None, tolerancing=None)
        if suffix != ".json":
            if image_fno is not None:
                record("image_fno", "frozen", image_fno, system.entrance_pupil_mm,
                       "exporting imageFNO as a fixed entrance pupil at the primary wavelength",
                       "Restore image f-number if the prescription changes")
            if reference != "stop":
                record("aiming_reference", "omitted", reference, None,
                       f"omitting {reference} aiming reference", "Restore the source reference before iterative aiming")
            system = replace(system, aiming="paraxial", aiming_reference="stop", image_fno=None)
    if suffix in (".yaml", ".yml"):
        if same_schema and (native or (study is not None and aiming is None)):
            # Preserve the study's original identifiers and syntax, including implicit defaults.
            data = metadata
        elif native:
            if any(face.comment for face in system.surfaces[2:-1:2]):
                record("rear_comments", "omitted", [f.comment for f in system.surfaces[2:-1:2]], None,
                       "native YAML has no rear surface comments", "Keep comments separately")
            data = prescription_data(system.native())
            prescription_from_dict(data)
        else:
            data = system.data()
        if same_schema and study is not None and aiming is not None and not native:
            data = dict(metadata, aiming=mode)
        text = yaml.safe_dump(data, sort_keys=False)
    elif suffix == ".json":
        text = json.dumps(to_optiland(system), indent=2) + "\n"
    elif suffix in (".zmx", ".seq"):
        try:
            text = write_vendor(system, suffix == ".zmx")
        except SceneError as exc:
            record("vendor_export", "unsupported", None, None, str(exc), "Revise the unsupported prescription")
            raise ConversionError(str(exc), diagnostics) from None
    else:
        raise SceneError("output must be .yaml, .zmx, .seq or Optiland .json")
    if strict and warnings:
        raise ConversionError(" / ".join(warnings), diagnostics)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    except OSError as exc:
        raise SceneError(f"cannot write {path}: {exc}") from None
    return dict(
        saved=str(path),
        surfaces=len(system.surfaces),
        wavelengths_nm=system.wavelengths_nm,
        fields_deg=system.fields_deg,
        entrance_pupil_mm=system.entrance_pupil_mm,
        image_fno=image_fno,
        aiming=mode,
        aiming_reference=reference,
        dispersion=dispersion,
        material_overrides=material_overrides or {},
        warnings=warnings,
        diagnostics=diagnostics,
    )
