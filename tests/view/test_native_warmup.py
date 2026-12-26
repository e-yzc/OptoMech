"""Native startup should leave the foreground document and user files alone."""

from types import SimpleNamespace
from unittest.mock import Mock

from optomech.view import workspace


def test_native_browsing_schedules_once_and_open_cancels(tmp_path, monkeypatch):
    timer = Mock()
    monkeypatch.setattr(workspace.threading, "Timer", timer)
    library = workspace.Workspace(tmp_path)
    library.listing()
    timer.assert_not_called()
    monkeypatch.setattr(workspace, "sys", SimpleNamespace(frozen=True))
    library.listing()
    library.listing()
    timer.assert_called_once_with(1.5, workspace._warm_kernels)
    timer.return_value.start.assert_called_once()
    (tmp_path / "sample.yaml").write_text("{}")
    library.document("sample.yaml")
    timer.return_value.cancel.assert_called_once()


def test_warmup_uses_bundled_scene_and_failure_is_nonfatal(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    workspace._warm_kernels()
    assert not capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(workspace, "STATIC", tmp_path)
    workspace._warm_kernels()
    assert "Skipping background trace warmup" in capsys.readouterr().err
