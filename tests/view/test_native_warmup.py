"""A native workspace can list designs without running a trace or importing CAD."""

from types import SimpleNamespace
from unittest.mock import Mock

from optomech.view import workspace


def test_native_home_needs_no_warmup(tmp_path, monkeypatch):
    thread = Mock()
    monkeypatch.setattr(workspace.threading, "Thread", thread)
    monkeypatch.setattr(workspace, "sys", SimpleNamespace(frozen=True))
    library = workspace.Workspace(tmp_path)
    assert library.listing()["examples"]
    thread.assert_not_called()
    assert not list(tmp_path.iterdir())
