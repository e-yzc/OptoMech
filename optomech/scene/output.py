"""Stage scene and plot replacements beside their destinations."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .values import SceneError


def check_output(path: Path, kind: str) -> os.stat_result | None:
    """Allow replacement of a writable regular file with a single name."""
    if "\0" in str(path):
        raise SceneError(f"cannot write {kind}: the output path contains a null character")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise SceneError(f"cannot write {kind} to '{path}': choose a regular file, not a directory or link")
    if not info.st_mode & 0o222 or not os.access(path, os.W_OK):
        raise SceneError(f"cannot write {kind} to '{path}': the file is read-only")
    return info


def _version(info: os.stat_result | None):
    return None if info is None else (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


class _Output:
    """One checked destination and a private staging folder on the same filesystem."""

    def __init__(self, stack: ExitStack, path: Path, kind: str):
        self.path, self.kind = path, kind
        self.before = check_output(path, kind)
        self.keep_backup = False
        folder = Path(tempfile.mkdtemp(dir=path.parent))
        self.staged = folder / ("image.png" if kind == "PNG" else "scene.yaml")
        stack.callback(self._cleanup)

    def _cleanup(self) -> None:
        if not self.keep_backup:
            shutil.rmtree(self.staged.parent)

    def prepare(self) -> None:
        current = check_output(self.path, self.kind)
        if _version(current) != _version(self.before):
            raise SceneError(f"cannot write {self.kind} to '{self.path}': the file changed during the operation")
        if current is not None:
            self.staged.chmod(current.st_mode & 0o777)


@contextmanager
def _publish_plot(plot: _Output, scene: _Output) -> Iterator[None]:
    """Publish the image first. Undo our change if the final YAML rename fails."""
    plot.prepare()
    backup = plot.staged.with_name("previous.png")
    if plot.before is not None:
        shutil.copy2(plot.path, backup, follow_symlinks=False)
        plot.prepare()
    published = _version(plot.staged.stat())
    try:
        plot.staged.replace(plot.path)
        yield
    except (OSError, SceneError, KeyboardInterrupt, SystemExit) as error:
        # An interrupt can arrive just after either rename succeeds. The private
        # staging names tell us whether the plot alone has been published.
        try:
            if (not plot.staged.exists() and scene.staged.exists()
                    and _version(plot.path.lstat()) == published):
                if plot.before is None:
                    plot.path.unlink()
                else:
                    # Keep the original if a second interrupt stops the rollback.
                    plot.keep_backup = True
                    backup.replace(plot.path)
                    plot.keep_backup = False
        except OSError as rollback:
            plot.keep_backup = plot.before is not None
            recovery = f" The original image is at '{backup}'." if plot.keep_backup else ""
            raise SceneError(f"cannot publish solved scene: {error}. Could not restore '{plot.path}': "
                             f"{rollback}.{recovery}") from None
        raise


@contextmanager
def scene_output(path: Path | None, *, kind: str = "scene", create_parents: bool = False,
                 png: Path | None = None) -> Iterator[tuple[Path | None, Path | None]]:
    """Stage all requested files, check both before publishing and always replace the scene last."""
    active, label = path, kind
    try:
        with ExitStack() as stack:
            if create_parents and path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
            scene = _Output(stack, path, kind) if path is not None else None
            active, label = png, "PNG"
            plot = _Output(stack, png, "PNG") if png is not None else None
            active, label = path, kind
            yield (scene.staged if scene else None, plot.staged if plot else None)
            if scene:
                scene.prepare()
            if plot and scene:
                active, label = png, "PNG"
                with _publish_plot(plot, scene):
                    active, label = path, kind
                    scene.prepare()  # the scene may have been edited while we backed up the plot
                    scene.staged.replace(scene.path)
            elif plot:
                active, label = png, "PNG"
                plot.prepare()
                plot.staged.replace(plot.path)
            elif scene:
                scene.staged.replace(scene.path)
    except (OSError, UnicodeError) as exc:
        raise SceneError(f"cannot write {label} to '{active}': {exc}") from None
