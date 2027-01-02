"""Process lifetime for the macOS desktop app."""

import ctypes
import threading
import time
import webbrowser
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4


@contextmanager
def instance(path: Path, *, native: bool = False, silent: bool = False):
    """Serialize simultaneous Finder/launcher starts, including on ephemeral ports."""
    import fcntl

    # Never unlink a locked file. A crash releases the lock, and the next
    # owner replaces the stale port before its server starts.
    with path.open("a+", encoding="ascii") as handle:
        deadline = time.monotonic() + 15
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                handle.seek(0)
                port = handle.read().strip()
                if port.isdecimal() and 0 < int(port) <= 65535:
                    if silent:
                        yield None
                        return
                    if native:
                        app = _library()
                        app.reopen_viewer.argtypes = [ctypes.c_int]
                        app.reopen_viewer.restype = None
                        app.reopen_viewer(int(port))
                    else:
                        webbrowser.open_new_tab(f"http://localhost:{port}/?tab={uuid4()}")
                    yield None
                    return
                if time.monotonic() > deadline:
                    raise TimeoutError("OptoMech is still starting. Try opening it again.") from None
                time.sleep(0.05)
        handle.truncate(0)

        def publish(port: int) -> None:
            handle.write(str(port))
            handle.flush()

        try:
            yield publish
        finally:
            handle.truncate(0)


def _library() -> ctypes.CDLL:
    return ctypes.CDLL(str(Path(__file__).parents[2] / "viewer.dylib"))


def run(server: ThreadingHTTPServer, address: str, desktop: bool) -> None:
    # CDLL releases the GIL while AppKit dispatches events on the main thread.
    app = _library()
    app.run_viewer.argtypes = [ctypes.c_char_p, ctypes.c_int]
    app.run_viewer.restype = None
    app.stop_viewer.argtypes = []
    app.stop_viewer.restype = None

    def listen() -> None:
        try:
            server.serve_forever()
        finally:
            app.stop_viewer()

    worker = threading.Thread(target=listen)
    worker.start()
    try:
        app.run_viewer(address.encode("ascii"), desktop)
    finally:
        server.shutdown()
        worker.join()
