"""Native startup should leave the foreground document and user files alone."""

from types import SimpleNamespace
from unittest.mock import Mock

from optomech.view import workspace


def test_native_warmup_starts_once_before_browsing(tmp_path, monkeypatch):
    thread = Mock()
    monkeypatch.setattr(workspace.threading, "Thread", thread)
    workspace.Workspace(tmp_path).listing()
    thread.assert_not_called()
    monkeypatch.setattr(workspace, "sys", SimpleNamespace(frozen=True))
    library = workspace.Workspace(tmp_path)
    thread.assert_called_once_with(target=workspace._warm_kernels, name="OptoMech warmup", daemon=True)
    thread.return_value.start.assert_called_once()
    library.listing()
    library.listing()
    (tmp_path / "sample.yaml").write_text("{}")
    library.document("sample.yaml")
    thread.return_value.start.assert_called_once()


def test_warmup_uses_bundled_scene_and_failure_is_nonfatal(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    workspace._warm_kernels()
    assert not capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(workspace, "STATIC", tmp_path)
    workspace._warm_kernels()
    assert "Skipping background trace warmup" in capsys.readouterr().err
