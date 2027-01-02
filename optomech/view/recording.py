"""A recorded agent session: a person's instruction, then each tool call an agent made through the MCP tools, with
what it said it was doing, the result it got and the bench as it stood after the call. The viewer replays one step
by step (`optomech view --session DIR`), for demos and for reviewing how an agent worked.

    python -m optomech.view.recording start DIR --title T --instruction TEXT [--scene FILE] [--agent NAME]
    python -m optomech.view.recording call DIR TOOL --say TEXT < args.json
    python -m optomech.view.recording finish DIR --say TEXT
    python -m optomech.view.recording tools

`tools` prints what an MCP client is told: the server's instructions, then each tool's arguments and description.

`call` runs the tool of `optomech.mcp_server` by that name with the JSON object on stdin as its arguments (`{}`
or nothing for none), prints its result as the MCP server would return it and records it; a mistake the agent can
fix is printed with exit 1 and recorded too. It is for an agent with a shell and no MCP connection to this
server: the tools are the same functions.

Paths a tool writes or reads (`path`, `output_path`, `png_path`, `scene_path`) are taken inside DIR: relative
to it, and refused outside it. Paths in what a tool returns (`saved`, `png`, a file named in a message) come back
relative to DIR too, both to the agent and in the step: a session holds no path of the machine it was recorded on,
so it can be moved and committed. The tools that open a server or download vendor files are not offered.

Start in a fresh folder. An existing session, steps directory or file named like the input scene is refused.
The folder: `session.json` (session_id, title, instruction, agent, start time, `steps`, and `final` once finished) and
`steps/K.json` per call (K from 1: `say`, `tool`, `args`, `ok`, `result` or `error`, `scene_yaml`). Step 0 is the
bench the person handed over (`--scene`, kept as `steps/0.json`), or none. A step's `scene_yaml` is the bench the
call looked at or made (the solved scene, for `optimize_scene`; also a scene the tool refused, so the bench an agent
tried stays to be seen), null for a call about no scene (a part lookup);
the bench shown at step K is the last one at or before it (`bench_at`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

TOOLS = ("scene_guide", "list_parts", "get_part", "check_scene", "trace_scene", "beam_profile", "optimize_scene",
         "parts_list", "save_scene", "export_step", "audit_parts")
PATH_ARGS = ("path", "output_path", "png_path", "scene_path")
_RESERVED = {"steps", "session.json", "session.notes.yaml", ".session.notes.yaml.lock"}


class RecordingError(ValueError):
    """A session folder or call that cannot be used; the message says what to change."""


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RecordingError(f"no session in {path.parent}: run `python -m optomech.view.recording start` "
                             f"first") from None


def _write(path: Path, data: Any, *, new: bool = False) -> None:
    """Publish complete JSON. Only the metadata of an existing session may be replaced."""
    fd, name = tempfile.mkstemp(dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
            f.write("\n")
        if new:
            path.hardlink_to(tmp)  # atomic publication without replacing an existing file or symlink
        else:
            tmp.replace(path)
    except FileExistsError:
        raise RecordingError(f"{path} already exists: choose a new recording folder") from None
    except OSError as e:
        raise RecordingError(f"cannot publish {path}: {e}") from None
    finally:
        tmp.unlink(missing_ok=True)


def start(folder: Path, title: str, instruction: str, scene: Path | None = None, agent: str | None = None) -> dict:
    """Start a recording without replacing a scene, previous recording or step files."""
    folder.mkdir(parents=True, exist_ok=True)
    session = folder / "session.json"
    if session.exists() or session.is_symlink():
        raise RecordingError(f"{folder} already holds a session: pick an empty folder")
    if scene is not None:
        given = folder / scene.name
        if scene.name.casefold() in _RESERVED:
            raise RecordingError(f"{scene.name} is reserved for recording files: rename the input scene")
        if given.exists() or given.is_symlink():
            raise RecordingError(f"{given} already exists: choose a new recording folder")
        text = scene.read_text(encoding="utf-8")
    steps = folder / "steps"
    try:
        steps.mkdir()
    except FileExistsError:
        raise RecordingError(f"{steps} already exists: choose a new recording folder") from None
    meta = {"session_id": uuid4().hex, "title": title, "instruction": instruction, "agent": agent,
            "started": datetime.now(UTC).isoformat(timespec="seconds"), "steps": 0, "final": None}
    if scene is not None:
        try:
            with given.open("x", encoding="utf-8") as f:
                f.write(text)
        except FileExistsError:
            raise RecordingError(f"{given} already exists: choose a new recording folder") from None
        meta["scene_file"] = scene.name
        _write(steps / "0.json", {"k": 0, "scene_yaml": text}, new=True)
    _write(session, meta, new=True)
    return meta


def _inside(folder: Path, value: str, *, writing: bool = False) -> str:
    p = Path(value).expanduser()
    target = p if p.is_absolute() else folder / p
    p = target.resolve()
    root = folder.resolve()
    if not p.is_relative_to(root):
        raise RecordingError(f"'{value}' is outside the session folder {folder}: give a path inside it, or a "
                             f"relative one")
    if writing:
        parts = p.relative_to(root).parts
        if not parts or parts[0].casefold() in _RESERVED:
            raise RecordingError(f"'{value}' is reserved for recording files: choose another output path")
        # Resolving a link before passing a destination to the tool would bypass its own output checks.
        if target.is_symlink() or (p.is_file() and p.stat().st_nlink > 1):
            raise RecordingError(f"'{value}' is a link: choose a separate output file")
    return str(p)


def _elsewhere(text: str) -> str:
    """`text` with the paths of this machine that lie outside the session named by a tag: the vendor cache as
    <vendor cache>, the home folder as ~. A recording says nothing of who made it or where."""
    from ..parts import vendor

    for root, tag in ((str(vendor.cache_dir().expanduser().resolve()), "<vendor cache>"), (str(Path.home()), "~")):
        if root in text:
            text = text.replace(root + os.sep, tag + "/").replace(root, tag)
    return text


def relative(value: Any, folder: Path) -> Any:
    """`value` with every path inside `folder` written relative to it (the folder itself as '.'), in strings at any
    depth of dicts and lists, and the machine's other paths named by a tag (_elsewhere)."""
    root = str(folder.resolve())
    if isinstance(value, str):
        if root not in value:
            return _elsewhere(value)
        # A path under the folder is written with '/' on every OS, so a session recorded on Windows reads the same
        # elsewhere: each one runs from the root to the next whitespace, quote or bracket.
        return _elsewhere(re.sub(re.escape(root) + r"(?:[\\/][^\s'\"`()\[\]{}<>,;]*)?",
                                 lambda m: m.group(0)[len(root) + 1:].replace(os.sep, "/") or ".", value))
    if isinstance(value, dict):
        return {k: relative(v, folder) for k, v in value.items()}
    if isinstance(value, list):
        return [relative(v, folder) for v in value]
    return value


def _bench(tool: str, args: dict, result: Any) -> str | None:
    if tool == "optimize_scene" and isinstance(result, dict) and result.get("scene_yaml"):
        return result["scene_yaml"]
    if isinstance(args.get("scene_yaml"), str):
        return args["scene_yaml"]
    if isinstance(args.get("scene_path"), str):
        try:
            return Path(args["scene_path"]).read_text(encoding="utf-8")
        except OSError:
            return None
    return None


def call(folder: Path, tool: str, args: dict, say: str) -> tuple[bool, Any]:
    """Run one tool and record it. Returns (ok, the result or the error text)."""
    from mcp.server.mcpserver.exceptions import ToolError

    from ..mcp import server as mcp_server

    meta = _read(folder / "session.json")
    if meta.get("final") is not None:
        raise RecordingError(f"the session in {folder} is finished")
    if tool not in TOOLS:
        raise RecordingError(f"unknown tool '{tool}'. Tools: {', '.join(TOOLS)}")
    if not isinstance(args, dict):
        raise RecordingError("the arguments must be a JSON object, {} for none")
    k = meta["steps"] + 1
    destination = folder / "steps" / f"{k}.json"
    if destination.exists() or destination.is_symlink():
        raise RecordingError(f"{destination} already exists: check the recording before making another call")
    run = dict(args)
    for key in PATH_ARGS:
        if isinstance(run.get(key), str):
            run[key] = _inside(folder, run[key], writing=key != "scene_path")
    try:
        result, ok = getattr(mcp_server, tool)(**run), True
    except ToolError as e:
        result, ok = str(e), False
    except TypeError as e:  # an argument the tool does not take
        result, ok = f"{tool}: {e}", False
    bench = _bench(tool, run, result if ok else None)
    result = relative(result, folder)
    step = {"k": k, "say": say, "tool": tool, "args": relative(run, folder), "ok": ok,
            ("result" if ok else "error"): result, "scene_yaml": bench,
            "at": datetime.now(UTC).isoformat(timespec="seconds")}
    _write(destination, step, new=True)
    meta["steps"] = k
    _write(folder / "session.json", meta)
    return ok, result


def finish(folder: Path, say: str) -> dict:
    meta = _read(folder / "session.json")
    meta["final"] = say
    meta["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    _write(folder / "session.json", meta)
    return meta


class Session:
    """A session folder, read for the viewer. Steps are read when asked for; the folder may still be growing."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.meta = _read(self.folder / "session.json")
        # {tool, ok} of steps 1, 2, ... as read so far: a recorded step file is not written again, so the summary
        # reads only the steps added since it was last made
        self._calls: list[dict] = []

    def refresh(self) -> None:
        run = self.identity, self.meta.get("started")
        self.meta = _read(self.folder / "session.json")
        if (self.identity, self.meta.get("started")) != run:  # another session in the folder
            self._calls = []

    @property
    def identity(self) -> str:
        """A movable recording's identity. For old recordings use only fields fixed at creation."""
        if self.meta.get("session_id"):
            return str(self.meta["session_id"])
        fixed = [self.meta.get(k) for k in ("started", "title", "instruction", "agent", "scene_file")]
        return "legacy-" + hashlib.sha256(json.dumps(fixed).encode()).hexdigest()

    @property
    def count(self) -> int:
        return int(self.meta["steps"])

    def step(self, k: int) -> dict | None:
        path = self.folder / "steps" / f"{k}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def bench_at(self, k: int) -> tuple[int, str] | None:
        """The bench shown at step k: (the step that last set it, its YAML), or None before any."""
        for j in range(k, -1, -1):
            s = self.step(j)
            if s and s.get("scene_yaml"):
                return j, s["scene_yaml"]
        return None

    def summary(self) -> dict:
        count = self.count
        del self._calls[count:]
        while len(self._calls) < count:
            s = self.step(len(self._calls) + 1)
            if s is None:  # not there yet (the folder is still being written): read again next time
                break
            self._calls.append({"tool": s.get("tool"), "ok": s.get("ok")})
        tools = [dict(c) for c in self._calls] + [{"tool": None, "ok": None}] * (count - len(self._calls))
        return {**{k: self.meta.get(k) for k in ("title", "instruction", "agent", "started", "finished", "final",
                                                  "scene_file")},
                "steps": self.count, "calls": tools}


def tools_text() -> str:
    """The server's instructions and each offered tool's signature and docstring, as an MCP client sees them."""
    import inspect

    from ..mcp import server as mcp_server

    out = [mcp_server.INSTRUCTIONS.strip(), "", "Tools (arguments as JSON on stdin of `call`):"]
    for name in TOOLS:
        fn = getattr(mcp_server, name)
        out += ["", f"## {name}{inspect.signature(fn)}", inspect.cleandoc(fn.__doc__ or "")]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m optomech.view.recording", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="open a session folder")
    s.add_argument("folder", type=Path)
    s.add_argument("--title", required=True)
    s.add_argument("--instruction", required=True, help="the person's request, as they wrote it")
    s.add_argument("--scene", type=Path, help="a scene the person hands over (copied into the folder)")
    s.add_argument("--agent", help="the model or agent doing the work")
    c = sub.add_parser("call", help="run one tool (JSON arguments on stdin) and record it")
    c.add_argument("folder", type=Path)
    c.add_argument("tool", choices=TOOLS)
    c.add_argument("--say", required=True, help="one or two sentences: what this call is for")
    f = sub.add_parser("finish", help="close the session with the agent's last message")
    f.add_argument("folder", type=Path)
    f.add_argument("--say", required=True)
    sub.add_parser("tools", help="print the server's instructions and the tools with their arguments")
    a = p.parse_args(argv)
    try:
        if a.cmd == "tools":
            print(tools_text(), end="")
        elif a.cmd == "start":
            print(json.dumps(start(a.folder, a.title, a.instruction, a.scene, a.agent), indent=1))
        elif a.cmd == "finish":
            print(json.dumps(finish(a.folder, a.say), indent=1))
        else:
            raw = "" if sys.stdin.isatty() else sys.stdin.read()
            try:
                args = json.loads(raw) if raw.strip() else {}
            except ValueError as e:
                raise RecordingError(f"stdin is not JSON: {e}") from None
            ok, result = call(a.folder, a.tool, args, a.say)
            print(result if isinstance(result, str) else json.dumps(result, indent=1))
            return 0 if ok else 1
    except RecordingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
