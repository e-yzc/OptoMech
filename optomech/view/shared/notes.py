"""Notes pinned to a scene: the sidecar file `<scene>.notes.yaml` next to the scene (`<DIR>/session.notes.yaml` for a
recorded session). The viewer writes it; the scene file is never touched. People and agents read it as plain YAML.

    scene: beam_expander.yaml          # the file the notes are about (for a session: session:<id>)
    next_id: 4                        # keeps retired ids out of circulation
    notes:
      - id: n3                         # unique within the file
        text: L2 looks 2 mm too far; the spot on cam_reflected is not collimated
        anchor:                        # what the note is pinned to: one of
          element: L2                  #   an element or source, at offset_mm in its own frame (local x, y and the
          offset_mm: [0, 0, 14.7]      #   axis), so the note follows it when the scene moves it
          # point_mm: [300, 50, 75]    #   or a fixed point in the table frame (mm)
          # ray: {id: 17, bounce: 2, t: 0.5,   # or a ray at fraction t along bounce, with branch after a split,
          #       launch: {source: HeNe, point_mm: [0, 0.4, 75], dir: [1, 0, 0], wavelength_nm: 632.8}}
          #   `launch` (written by the viewer) is where the ray started: the note follows the ray launched nearest
          #   to it, so it stays on its ray when the ray ids move (a source's `rays` changed); without it, the id
          #   alone is used (files written before 2026-12-08)
        point_mm: [198.4, 0, 89.7]     # where the note was last drawn (world mm): kept so it can still be placed when
                                       # its element or ray is gone
        step: 3                        # sessions only: the step the note belongs to (0 = the bench handed over)
        resolved: false
        created: 2026-12-08T10:41:07Z  # UTC, ISO 8601
        updated: 2026-12-08T10:41:07Z

Positions are mm, in the scene's frame (table top z = 0). An element's frame is the one the engine traces it with:
local z is its optical axis (a mirror's normal), and `world = position + offset_mm @ frame`.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml

from ...scene.yaml_input import load_yaml

ANCHOR_KINDS = ("element", "point", "ray")
_TEXT_MAX = 20000
_lock = threading.Lock()


class NoteError(ValueError):
    """A note that cannot be stored as asked; the message says what to change."""


class StaleNote(NoteError):
    """Another edit already changed or removed this note."""


@contextmanager
def _exclusive(path: Path):
    """Serialize edits across viewers. Lock a stable sibling because each save replaces the sidecar's inode."""
    if sys.platform == "emscripten":
        # Each browser worker owns a private in-memory filesystem without flock or hard links.
        with _lock:
            yield
        return
    lock = path.with_name(f".{path.name}.lock")
    try:
        with _lock, lock.open("a+b") as f:
            if sys.platform == "win32":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX)
            yield  # closing the descriptor releases the lock, even if the process crashes
    except OSError as e:
        raise NoteError(f"cannot edit {path}: {e}") from None


def sidecar_path(target: str | Path) -> Path:
    """The notes file of a scene file (`scene.yaml` -> `scene.notes.yaml`)."""
    p = Path(target)
    return p.with_name(p.stem + ".notes.yaml")


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat().replace("+00:00", "Z")


def _vec(v, who: str, *, exact: bool = False) -> list[float]:
    if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(c, (int, float)) and not isinstance(c, bool)
                                                                   for c in v)):
        raise NoteError(f"{who} must be three numbers (mm)")
    return [float(c) if exact else round(float(c), 4) for c in v]


def _clean_launch(v) -> dict:
    if not isinstance(v, dict) or not isinstance(v.get("wavelength_nm"), (int, float)) or isinstance(
            v.get("wavelength_nm"), bool) or not (v.get("source") is None or isinstance(v.get("source"), str)):
        raise NoteError("anchor.ray.launch must be {source: name, point_mm: [x, y, z], dir: [x, y, z], wavelength_nm}")
    return {"source": v.get("source"), "point_mm": _vec(v.get("point_mm"), "anchor.ray.launch.point_mm", exact=True),
            "dir": _vec(v.get("dir"), "anchor.ray.launch.dir", exact=True), "wavelength_nm": float(v["wavelength_nm"])}


def _clean_anchor(a) -> dict:
    if not isinstance(a, dict):
        raise NoteError("a note's 'anchor' must be a mapping with 'element', 'point_mm' or 'ray'")
    if "element" in a:
        if not isinstance(a["element"], str) or not a["element"]:
            raise NoteError("anchor.element must be an element or source name")
        return {"element": a["element"], "offset_mm": _vec(a.get("offset_mm", [0, 0, 0]), "anchor.offset_mm")}
    if "ray" in a:
        r = a["ray"]
        if not isinstance(r, dict) or not isinstance(r.get("id"), int) or isinstance(r.get("id"), bool):
            raise NoteError("anchor.ray must be {id: int, bounce: int, t: number}")
        bounce = r.get("bounce", 0)
        t = r.get("t", 0.5)
        if not isinstance(bounce, int) or not isinstance(t, (int, float)):
            raise NoteError("anchor.ray must be {id: int, bounce: int, t: number}")
        out: dict[str, Any] = {"id": r["id"], "bounce": bounce, "t": min(max(float(t), 0.0), 1.0)}
        if (branch := r.get("branch")) is not None:
            if not isinstance(branch, str) or len(branch) != 32 or any(c not in "0123456789abcdef" for c in branch):
                raise NoteError("anchor.ray.branch must be the branch key of a displayed segment")
            out["branch"] = branch
        if r.get("launch") is not None:
            out["launch"] = _clean_launch(r["launch"])
        return {"ray": out}
    if "point_mm" in a:
        return {"point_mm": _vec(a["point_mm"], "anchor.point_mm")}
    raise NoteError("a note's 'anchor' needs 'element', 'point_mm' or 'ray'")


def _legacy_session(path: Path, data: dict) -> bool:
    """Old viewers stored the session folder. Accept a move only for step notes beside their recording."""
    label = data["scene"]
    if (path.name != "session.notes.yaml" or not (path.parent / "session.json").is_file()
            or label.startswith("session:") or "\0" in label
            or not all(type(n.get("step")) is int and n["step"] >= 0 for n in data["notes"])):
        return False
    old = Path(label)
    try:
        return old.samefile(path.parent)
    except FileNotFoundError:
        # A relative path from another working directory or a recording moved with its folder name intact.
        return bool(data["notes"]) and PureWindowsPath(label).name == path.parent.resolve().name
    except OSError:
        return False


def read(path: str | Path, scene: str | None = None) -> dict:
    """Read only a recognizable sidecar. An absent file alone starts an empty collection."""
    p = Path(path)
    if p.is_symlink():
        raise NoteError(f"{p} is a symbolic link: use a regular notes file")
    try:
        data = load_yaml(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"scene": None, "notes": []}
    except (OSError, UnicodeError, yaml.YAMLError) as e:
        raise NoteError(f"cannot read {p} as a notes file: {e}") from None
    if (not isinstance(data, dict) or data.keys() - {"scene", "notes", "next_id"}
            or not isinstance(data.get("scene"), str) or not data["scene"] or not isinstance(data.get("notes"), list)
            or type(data.get("next_id", 1)) is not int or data.get("next_id", 1) < 1):
        raise NoteError(f"{p} is not a notes file: expected 'scene' and a 'notes' list")
    ids: set[str] = set()
    for n in data["notes"]:
        if (not isinstance(n, dict) or not isinstance(n.get("id"), str) or not n["id"] or n["id"] in ids
                or not isinstance(n.get("text"), str)):
            raise NoteError(f"{p}: each note needs a unique string id and text")
        ids.add(n["id"])
        _clean_anchor(n.get("anchor"))
        # YAML reads an unquoted ISO time as a datetime.
        for k in ("created", "updated"):
            if isinstance(n.get(k), (_dt.datetime, _dt.date)):
                v = n[k]
                if isinstance(v, _dt.datetime) and v.tzinfo is not None:
                    v = v.astimezone(_dt.UTC).replace(tzinfo=None)
                n[k] = v.isoformat() + ("Z" if isinstance(v, _dt.datetime) else "")
    if scene is not None and data["scene"] != scene:
        if not (scene.startswith("session:") and _legacy_session(p, data)):
            raise NoteError(f"{p} belongs to {data['scene']!r}, not {scene!r}")
    return data


def revision(note: dict) -> str:
    """Fingerprint the stored fields, including hand edits and notes made before revision checks."""
    return hashlib.sha256(json.dumps(note, sort_keys=True).encode()).hexdigest()


def _next_id(notes: list[dict]) -> int:
    return 1 + max((int(n["id"][1:]) for n in notes
                    if n["id"].startswith("n") and n["id"][1:].isdecimal()), default=0)


class _Dumper(yaml.SafeDumper):
    """Safe YAML with short lists of numbers on one line ([0, 0, 14.7]), as a person writes a vector."""


def _list(dumper, data):
    flow = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


_Dumper.add_representer(list, _list)


def write(path: str | Path, scene: str, notes: list[dict]) -> None:
    """Write the sidecar whole (a reader sees the old file or the new one)."""
    p = Path(path)
    with _exclusive(p):
        _replace(p, scene, notes, read(p, scene))


def _replace(p: Path, scene: str, notes: list[dict], old: dict) -> None:
    """Publish an edit while holding the lock acquired before reading old."""
    next_id = max(old.get("next_id", 1), _next_id(old["notes"]), _next_id(notes))
    header = ("# optomech notes (written by `optomech view`; the format is in scene/guide/notes.md).\n"
              "# Anchors: element + offset_mm in its frame, point_mm in the table frame, or a ray's segment.\n")
    body = yaml.dump({"scene": scene, "next_id": next_id, "notes": notes}, Dumper=_Dumper, sort_keys=False,
                     allow_unicode=True, width=110)
    try:
        with tempfile.TemporaryDirectory(dir=p.parent) as folder:
            tmp = Path(folder) / "notes.yaml"
            tmp.write_text(header + body, encoding="utf-8")
            if old["scene"] is None and sys.platform != "emscripten":
                os.link(tmp, p)  # exclusive creation, even if another file just appeared
            else:
                if read(p, scene) != old:
                    raise StaleNote(f"{p} changed: reload the notes before saving")
                os.replace(tmp, p)
    except OSError as e:
        raise NoteError(f"cannot save notes to {p}: {e}") from None


def apply(path: str | Path, scene: str, op: dict) -> dict:
    """One edit of the sidecar: {'op': 'create' | 'update' | 'delete', 'note': {...}} (by 'id' and 'revision').
    Returns the note as stored (for delete, its id). NoteError if the edit is malformed."""
    if not isinstance(op, dict) or op.get("op") not in ("create", "update", "delete"):
        raise NoteError("a notes request is {'op': 'create' | 'update' | 'delete', 'note': {...}}")
    note = op.get("note")
    if not isinstance(note, dict):
        raise NoteError("'note' must be a mapping")
    with _exclusive(Path(path)):
        data = read(path, scene)
        notes = list(data["notes"])
        now = _now()
        create = op["op"] == "create"
        if create:
            k = max(data.get("next_id", 1), _next_id(notes))
            out: dict[str, Any] = {"id": f"n{k}"}
        else:
            i = next((i for i, n in enumerate(notes) if n["id"] == note.get("id")), None)
            if i is None or note.get("revision") != revision(notes[i]):
                raise StaleNote(f"note {note.get('id')!r} changed or was removed: reload before editing it")
            if op["op"] == "delete":
                notes.pop(i)
                _replace(Path(path), scene, notes, data)
                return {"id": note["id"], "deleted": True}
            out = notes[i] = dict(notes[i])
        if create or "text" in note:
            text = note.get("text", "")
            if not isinstance(text, str) or len(text) > _TEXT_MAX:
                raise NoteError(f"'text' must be a string of at most {_TEXT_MAX} characters")
            out["text"] = text
        if not create and "resolved" in note:
            out["resolved"] = bool(note["resolved"])
        if create or "anchor" in note:
            out["anchor"] = _clean_anchor(note.get("anchor"))
        if "point_mm" in note:
            out["point_mm"] = _vec(note["point_mm"], "point_mm")
        if create:
            step = note.get("step")
            if step is not None:
                if not isinstance(step, int) or step < 0:
                    raise NoteError("'step' must be a step number, 0 or more")
                out["step"] = step
            out.update(resolved=bool(note.get("resolved", False)), created=now)
            notes.append(out)
        out["updated"] = now
        _replace(Path(path), scene, notes, data)
    return {**out, "revision": revision(out)}


def element_frames(scene) -> dict[str, tuple[list[float], list[list[float]]]]:
    """Name -> (position, frame rows) of every element and source of a scene, the frames notes are pinned in."""
    out = {}
    for el in scene.elements:
        out[el.name] = (list(el.position), [list(r) for r in el.surfaces[0].frame])
    for s in scene.sources:
        out[s.name] = (list(s.position), [list(r) for r in s.frame])
    return out


def place(notes: list[dict], frames: dict, ray_point=None, match_ray=None) -> list[dict]:
    """Each note with `at_mm`, where to draw it now, and `orphaned` when its element or ray is gone (drawn at its
    last `point_mm`). `ray_point(id, bounce, t, branch)` gives a traced ray's point, or None. `match_ray(launch, id)` gives
    the traced ray launched nearest to a ray anchor's `launch` and how far off (mm), or None when its source or
    wavelength is gone: a note with a launch is drawn on that ray, and carries `ray_now` (its id) and
    `ray_off_mm` where that is not the stored id. A ray anchor without a launch (an older file) goes by its id."""
    out = []
    for n in notes:
        a, at, orphan = n.get("anchor") or {}, None, False
        if "element" in a:
            f = frames.get(a["element"])
            if f is not None:
                pos, R = f
                o = a.get("offset_mm") or [0, 0, 0]
                at = [pos[i] + sum(o[j] * R[j][i] for j in range(3)) for i in range(3)]
            else:
                orphan = True
        elif "ray" in a and ray_point is not None:
            r = a["ray"]
            ray_id, extra = r["id"], {}
            if r.get("launch") and match_ray is not None:
                got = match_ray(r["launch"], r["id"])
                if got is None:
                    ray_id = None
                elif got[0] != r["id"]:
                    ray_id, extra = got[0], {"ray_now": got[0], "ray_off_mm": round(float(got[1]), 4)}
            at = None if ray_id is None else ray_point(ray_id, r.get("bounce", 0), r.get("t", 0.5), r.get("branch"))
            orphan = at is None
            if at is None:
                at = n.get("point_mm")
            out.append({**n, **extra, "at_mm": None if at is None else [round(float(c), 4) for c in at],
                        "orphaned": orphan})
            continue
        elif "point_mm" in a:
            at = list(a["point_mm"])
        if at is None:
            at = n.get("point_mm")
        out.append({**n, "at_mm": None if at is None else [round(float(c), 4) for c in at], "orphaned": orphan})
    return out


def local_offset(frames: dict, element: str, world: list[float]) -> list[float]:
    """The offset in an element's frame of a world point (inverse of `place`)."""
    pos, R = frames[element]
    d = [world[i] - pos[i] for i in range(3)]
    return [round(sum(d[i] * R[j][i] for i in range(3)), 4) for j in range(3)]
