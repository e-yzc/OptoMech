"""Encode drawing, measurement and note responses for the viewer."""

from __future__ import annotations

import json
import struct

import numpy as np

from ..scene import SceneError
from .bench.payload import (
    clean_drawing,
    ray_point,
)
from .documents import StaleVersion
from .shared import notes

RAY_FORMAT = "application/vnd.optomech.rays-v1"


def drawing_bytes(drawing: dict) -> tuple[bytes, str]:
    """Two row counts, seven little-endian doubles per row, then the JSON metadata.

    Ordinary JSON clients and non-finite coordinates keep their existing encoding.
    """
    if isinstance(drawing["segments"], np.ndarray) and isinstance(drawing["ghost_segments"], np.ndarray):
        metadata = dict(drawing)
        segments, ghosts = metadata.pop("segments"), metadata.pop("ghost_segments")
        # join accepts contiguous array buffers directly. Avoid two full
        # temporary byte strings for each interactive ray refresh.
        return b"".join((struct.pack("<II", len(segments), len(ghosts)), np.ascontiguousarray(segments),
                         np.ascontiguousarray(ghosts), json.dumps(clean_drawing(metadata)).encode())), RAY_FORMAT
    plain = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in drawing.items()}
    return json.dumps(clean_drawing(plain)).encode(), "application/json"


def _measurement(traced, kind: str, params: dict, moving: bool = False) -> dict:
    from ..analysis.field_quality import FIELD_QUALITIES
    from .bench.profiles import physical_profile, profile
    from .bench.throughput import relative_to, throughput

    source = params.get("source") or None
    name = params.get("detector") or ""
    model = params.get("model") or ("rays" if kind == "throughput" else "field")
    direction = params.get("direction") or ("forward" if model == "physical" else "both")
    quality = "full"
    if kind == "profile" and model in ("field", "physical"):
        quality = params.get("field_quality", "quick" if moving else "full")
        if quality not in (*FIELD_QUALITIES, "quick"):
            raise SceneError("Choose quick, fast, progressive or full for field_quality.")
        if quality == "progressive":  # The viewer makes separate requests for each stage.
            quality = "full"
        if moving and model == "physical":
            return {"deferred": True}
        if (moving and params.get("field_quality") == "quick"
                and traced.scene.with_direction(name, direction) is not traced.scene):
            # Selecting one crossing on a two-way monitor needs a separate trace.
            return {"deferred": True}
    # Keep one preview apart from the full profile. Publish (key, result)
    # together because requests may race.
    key: tuple = (source, direction, model, name, moving if kind == "profile" else False, quality)
    slot = "profile_preview" if quality != "full" else kind
    if kind == "profile" and model == "physical":
        # Preserve both grids when comparing with the ray or beamlet profile.
        slot = "physical_" + slot
        key = (*key, tuple((traced.scene.physical_field or {}).items()))
    cached = traced.measurements.get(slot)
    if kind == "throughput":
        reference = params.get("reference") or None
        if cached and cached[0] == key:
            return relative_to(cached[1], reference)
        reading = throughput(traced.scene, traced.res, source, reference, direction, model, moving=moving)
        traced.measurements[kind] = (key, reading)
        return reading
    if cached and cached[0] == key:
        return cached[1]
    if model == "physical":
        out = physical_profile(traced.scene, name, source, direction, preview=quality != "full")
    else:
        samples = {"quick": 65, "fast": 91, "full": 181}[quality]
        out = profile(traced.scene, traced.res, name, source, direction, model, samples=samples)
        if quality != "full":
            out.update(samples=samples, ray_limit=getattr(traced, "field_ray_limit", None))
    if quality != "full":
        out.update(field_quality=quality, provisional=True)
    out["position"] = next(list(e.position) for e in traced.scene.elements if e.name == name)
    out["launched_power"] = sum(s.power for s in traced.scene.sources if not source or s.name == source)
    traced.measurements[slot] = (key, out)
    return out


def _notes_label(doc) -> str:
    return f"session:{doc.replay.identity}" if doc.kind == "session" else doc.path.name


def _notes_for(doc, step: int | None, version: str | None = None) -> list[dict]:
    """The notes of the document, placed on what is shown (in a session: on the step's bench, its own notes
    first and flagged `here`, then those of other steps; also on a step without a bench). `version`: the version
    the page draws; one no longer traced raises StaleVersion."""
    doc.check(step, version)
    stored = [{**n, "revision": notes.revision(n)} for n in notes.read(doc.notes_path, _notes_label(doc))["notes"]]
    try:
        placed = doc.traced_at(step, version).placed(stored)
    except StaleVersion:
        raise
    except (SceneError, ValueError):
        placed = [{**n, "at_mm": n.get("point_mm"), "orphaned": True} for n in stored]
    if doc.kind == "session":
        k = doc._step(step)
        for n in placed:
            n["here"] = n.get("step", 0) == k
    return placed


def _edit_notes(doc, request: dict, step: int | None, version: str | None = None) -> dict:
    """Store one edit of the notes. An element anchor may come as {'element', 'at_mm'} (a picked world point): it
    is kept as the offset in the element's frame, so it follows the element. `version`: the version the page draws
    (for a new note, the one it was pinned on); a scene file or step changed since then is refused (its elements and
    ray ids may have moved), and an anchor is placed on exactly that version. A session's step is its own bench,
    which `step` names."""
    note = request.get("note") if isinstance(request, dict) else None
    if version or doc.kind == "session":
        if doc.kind == "scene":
            doc.current()  # the file as it is now: a note pinned on an older version is refused even before a poll
        try:
            doc.check(step, version)
        except StaleVersion:
            if isinstance(request, dict) and request.get("op") == "create":
                raise notes.StaleNote("the scene changed after this note was pinned (its elements or rays may have "
                                      "moved): pin the note again on the scene shown now") from None
            raise
    if isinstance(note, dict) and isinstance(note.get("anchor"), dict):
        a = note["anchor"]
        if "element" in a and "at_mm" in a:
            frames = doc.traced_at(step, version).frames
            if a["element"] not in frames:
                raise notes.NoteError(f"no element or source '{a['element']}' in the scene shown")
            note["anchor"] = {"element": a["element"], "offset_mm": notes.local_offset(frames, a["element"], a["at_mm"])}
            note.setdefault("point_mm", a["at_mm"])
        if "ray" in a and "element" not in a:
            r = notes._clean_anchor(a)["ray"]
            traced = doc.traced_at(step, version)
            point = ray_point(traced.res, r["id"], r["bounce"], r["t"], r.get("branch"), traced.scene)
            launch = traced.launches.of(r["id"])
            if point is None or launch is None:
                raise notes.NoteError(f"ray {r['id']}, bounce {r['bounce']}: no matching branch in the scene shown; "
                                      "pick the segment again")
            r["launch"] = launch
            note["anchor"], note["point_mm"] = {"ray": r}, point
        if doc.kind == "session" and request.get("op") == "create":
            note["step"] = doc._step(step)
    return notes.apply(doc.notes_path, _notes_label(doc), request)
