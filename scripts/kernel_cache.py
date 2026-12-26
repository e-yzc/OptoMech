"""Stable Numba cache for bundled kernels, independent of the launch directory."""

import hashlib
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path


def _install(seed: Path, target: Path) -> None:
    """Publish the bundled entries together. Never replace a user's compiled specializations."""
    if target.exists() or not seed.is_dir() or seed.is_symlink():
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "cache"
        staged.mkdir(mode=0o700)
        for module in seed.glob("optomech.*"):
            if not module.is_dir() or module.is_symlink():
                continue
            destination = staged / module.name
            destination.mkdir(mode=0o700)
            for entry in module.iterdir():
                if entry.suffix in (".nbc", ".nbi") and not entry.is_symlink() and entry.is_file():
                    shutil.copyfile(entry, destination / entry.name)
        try:
            staged.rename(target)
        except OSError:
            if not target.is_dir():  # Another instance may have finished first.
                raise


def configure(cache: Path) -> None:
    """Called before importing Numba. Only bundled resources may supply executable cache data."""
    cache.mkdir(mode=0o700, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(cache)
    if not getattr(sys, "frozen", False):
        return
    bundle = Path(sys._MEIPASS)
    token = bundle / "kernel-build-id"
    build_id = token.read_bytes().strip() if token.is_file() else b""
    if re.fullmatch(b"[0-9a-f]{64}", build_id):
        stamp = build_id.decode("ascii")
        resources = bundle.parent / "Resources" if sys.platform == "darwin" else bundle
        try:
            _install(resources / "kernel-seed" / stamp, cache / stamp)
        except OSError:
            # The seed is optional. Numba can still compile on demand.
            pass
    else:
        with open(sys.executable, "rb") as executable:
            stamp = hashlib.file_digest(executable, "sha256").hexdigest()
    FrozenLocator.root = cache / stamp
    os.environ["NUMBA_CACHE_LOCATOR_CLASSES"] = (
        f"{__name__}.FrozenLocator,UserProvidedCacheLocator,InTreeCacheLocator,"
        "UserWideCacheLocator,IPythonCacheLocator,ZipCacheLocator"
    )


class FrozenLocator:
    """Numba locator for OptoMech only. Numba still checks its version, ABI, signatures and CPU."""

    root: Path

    @classmethod
    def from_function(cls, py_func, py_file):
        module = py_func.__module__ or ""
        if not module.startswith("optomech.") or not all(s.isidentifier() for s in module.split(".")):
            return None
        locator = cls()
        locator._py_file = py_file
        locator._directory = cls.root / module
        locator._line = py_func.__code__.co_firstlineno
        try:
            locator.ensure_cache_path()
        except OSError:
            return None
        return locator

    def ensure_cache_path(self):
        self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        tempfile.TemporaryFile(dir=self._directory).close()

    def get_cache_path(self):
        return str(self._directory)

    def get_source_stamp(self):
        return self.root.name

    def get_disambiguator(self):
        return str(self._line)
