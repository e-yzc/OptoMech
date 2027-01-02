"""Run the platform webview separately from the frozen Python runtime."""

import os
import subprocess
import sys
import threading
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path


def _window(address: str) -> subprocess.Popen:
    root = Path(__file__).parents[2] / "desktop"
    env = os.environ.copy()
    if sys.platform == "win32":
        command = [str(root / "Viewer.exe"), address]
    else:
        # PyInstaller's bundled libraries can break system GTK and WebKit.
        env.pop("LD_LIBRARY_PATH", None)
        if original := env.get("LD_LIBRARY_PATH_ORIG"):
            env["LD_LIBRARY_PATH"] = original
        command = ["/usr/bin/python3", "-I", str(root / "gtk_viewer.py"), address]
    return subprocess.Popen(command, env=env)


def run(server: ThreadingHTTPServer, address: str) -> None:
    try:
        window = _window(address)
    except OSError:
        threading.Thread(target=webbrowser.open, args=(address,), daemon=True).start()
        server.serve_forever()
        return

    def wait_for_close() -> None:
        if window.wait() == 0:
            server.shutdown()
        else:
            webbrowser.open(address)

    threading.Thread(target=wait_for_close, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        if window.poll() is None:
            window.terminate()
            window.wait()
