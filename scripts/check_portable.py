"""Run the packaged viewer with no Python or uv on PATH and a temporary workspace."""

import argparse
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


def check(executable, home=None, *, expect_update=False, with_cad=True, cli=False):
    with tempfile.TemporaryDirectory() as directory:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = os.environ.copy()
        if home is not None:
            env.update(HOME=str(home), USERPROFILE=str(home))
            env["OPTOMECH_SMOKE_TEST"] = "1"
            if os.name == "nt":
                # SHGetFolderPath checks that the redirected profile's cache directory exists.
                for variable, folder in (("LOCALAPPDATA", "Local"), ("APPDATA", "Roaming")):
                    path = home / "AppData" / folder
                    path.mkdir(parents=True, exist_ok=True)
                    env[variable] = str(path)
        for name in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
            env.pop(name, None)
        env["PATH"] = os.path.join(os.environ["SystemRoot"], "System32") if os.name == "nt" else "/usr/bin:/bin"
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        def request(path, data=None):
            req = urllib.request.Request(f"http://127.0.0.1:{port}" + path,
                                         None if data is None else json.dumps(data).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with client.open(req, timeout=240) as response:
                    return response.read()
            except urllib.error.HTTPError as exc:
                raise RuntimeError(exc.read().decode()) from exc

        cmd = [str(executable.resolve())]
        if cli:
            cmd.append("view")
        cmd.extend(["--workspace", directory, "--port", str(port), "--no-browser"])
        process = subprocess.Popen(cmd, cwd=directory, env=env)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Launcher exited with code {process.returncode}")
                try:
                    document = request("/")
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("Viewer did not start")
            assert b"Quit OptoMech" in document
            assert b'/licenses.txt' in document
            licenses = request("/licenses.txt")
            assert b"Kramer Harrison" in licenses and b"Three.js" in licenses
            if with_cad:
                for name in (b"OCCT_LGPL_EXCEPTION.txt", b"LICENSE_LGPL_21.txt", b"BUILD-MANIFEST.txt",
                             b"CORRESPONDING-SOURCE.txt", b"THIRD-PARTY-NOTICES.txt"):
                    assert b"/" + name + b" ---" in licenses, name
            listing = json.loads(request("/api/designs"))
            assert listing["examples"] and listing["designs"] == []
            if home is not None:  # Only change preferences in an isolated profile.
                folder = Path(directory).resolve() / "New home"
                folder.mkdir()
                assert json.loads(request("/api/home", {"folder": str(folder)}))["folder"] == str(folder)
                assert json.loads(request("/api/designs"))["folder"] == str(folder)
            assert b"Lens Design" in request("/lens.html")
            lens = json.loads(request("/api/designs", {"name": "Lens", "template": "lens"}))
            opened = json.loads(request("/api/lens/open", {"file": lens["file"], "preview": 32}))
            prescription = opened["design"]["p"]
            assert prescription["N"] == 0
            prescription.update(N=2, R1=50, T1=3, M1="N-BK7", D1=10, K1=0, R2=-50, T2=47, M2="Air", D2=10, K2=0)
            traced = json.loads(request("/api/lens/trace", {"p": prescription, "verify": True}))
            assert traced["pupil"]["ok"] and traced["rows"][0]["hits"] == 32
            file = json.loads(request("/api/designs", {"name": "Focus", "template": "focus"}))["file"]
            api = f"/design/{file}/api/"
            scene = json.loads(request(api + "scene?defer_collisions=1"))
            assert scene["report"]["detectors"]["Camera"]["power"] > 0
            assert scene["report"]["collisions"] is None
            checked = json.loads(request(api + "collisions?version=" + scene["version"]))
            assert checked["version"] == scene["version"]
            assert json.loads(request(api + "scene"))["report"]["collisions"] == checked["collisions"]
            if with_cad:
                assert checked["collision_bodies"]["mode"] == "cad"
                assert len(request(api + "model?part=LA1509-A")) > 100
            else:
                assert scene["cad_available"] is False and scene["schematic_rays"]
                assert checked["collision_bodies"]["mode"] == "primitives"
                assert "approximate" in checked["collision_bodies"]["note"]
                assert not any(shape["vendor"] for shape in scene["shapes"])
            if expect_update:
                for _ in range(120):
                    if json.loads(request("/api/update"))["ready"]:
                        print("Signed runtime staged and workspace notified.", flush=True)
                        break
                    time.sleep(0.5)
                else:
                    raise TimeoutError("No update notification")
            mode = "CAD preview" if with_cad else "schematic and approximate collisions"
            if not cli:  # Only the desktop app exposes /api/quit.
                assert json.loads(request("/api/quit", {}))["stopped"]
                assert process.wait(timeout=30) == 0
                mode += " and shutdown"
            print(f"Workspace, ray trace, detector, {mode} passed.")
        except Exception:
            if home is not None:
                log = home / ".optomech/viewer.log"
                if log.exists():
                    print(log.read_text(encoding="utf-8", errors="replace")[-5000:], flush=True)
            raise
        finally:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False)
                if process.poll() is None:
                    process.kill()
                process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--without-cad", action="store_true")
    parser.add_argument("--cli", action="store_true", help="Launch the standalone CLI's view command")
    args = parser.parse_args()
    check(args.executable, with_cad=not args.without_cad, cli=args.cli)
