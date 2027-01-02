"""The static PNG (view/render.py): what it draws stays bounded however many ghost segments a trace keeps."""

from __future__ import annotations

import json
from unittest.mock import Mock

import matplotlib.collections as mcoll
import numpy as np
import pytest
import yaml
from physics_bench import CHIEF_ONLY, call, det, gaussian

from optomech.cli import main
from optomech.engine.trace import trace
from optomech.scene import SceneError, scene_from_dict
from optomech.view.shared import render

WINDOW = {"name": "W", "type": "lens", "position": [50, 0, 0], "r1": 1e9, "r2": -1e9, "thickness": 10,
          "diameter": 25, "material": 1.5, "axis": [1, 0, 0]}


def test_png_draws_at_most_its_cap_of_ghost_segments(tmp_path, monkeypatch):
    scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "diameter": 10, "wavelength_nm": 633, "rays": 50}],
                             "elements": [WINDOW, det(100, diameter=30)]})
    res = trace(scene, ghost_order=2)
    # Many more ghost segments than the cap, all of rays the drawing keeps.
    n = 5 * render.GHOST_SEGMENTS_MAX
    rng = np.random.default_rng(0)
    rays = np.resize(np.unique(res.seg_ray), n)
    res.ghost_segments = {"start": rng.normal(size=(n, 3)) * 10, "end": rng.normal(size=(n, 3)) * 10, "ray": rays,
                          "surface": np.zeros(n, dtype=np.int64), "wavelength_nm": np.full(n, 633.0),
                          "bounce": np.ones(n, dtype=np.int64), "blocker": np.full(n, -1, dtype=np.int64),
                          "order": np.ones(n, dtype=np.int64)}
    drawn: list[tuple[int, object]] = []
    Base = mcoll.LineCollection

    class Spy(Base):  # type: ignore[misc, valid-type]
        def __init__(self, segments, *args, **kwargs):
            drawn.append((len(segments), kwargs.get("colors")))
            super().__init__(segments, *args, **kwargs)

    monkeypatch.setattr(mcoll, "LineCollection", Spy)
    out = render.render_png(scene, res, tmp_path / "out.png")
    assert out.exists()
    ghosts = [k for k, colors in drawn if isinstance(colors, str) and colors == render.GHOST_COLOR]
    assert len(ghosts) == 2  # top and side view
    assert all(0 < k <= render.GHOST_SEGMENTS_MAX for k in ghosts), ghosts
    assert all(k >= render.GHOST_SEGMENTS_MAX // 2 for k in ghosts), ghosts  # every k-th, not a handful


def test_plot_and_sensor_check_actual_png_paths_before_writing(tmp_path, capsys):
    source = tmp_path / "bench.yaml"
    source.write_text(yaml.safe_dump(dict(sources=[CHIEF_ONLY], elements=[dict(det(100), pixel_um=50)])))
    plot, image = tmp_path / "plot", tmp_path / "plot.png"
    assert main(["trace", str(source), "--png", str(plot), "--irradiance", "det", str(image)]) == 2
    assert "different paths" in json.loads(capsys.readouterr().out)["error"]
    assert not image.exists()
    assert main(["optimize", str(source), "--png", str(plot), "-o", str(image)]) == 2
    assert "different paths" in json.loads(capsys.readouterr().out)["error"]
    assert not image.exists()
    image.write_bytes(b"old plot")
    assert main(["trace", str(source), "--png", str(plot)]) == 0
    assert json.loads(capsys.readouterr().out)["png"] == str(image)
    assert image.read_bytes().startswith(b"\x89PNG") and not plot.exists()


@pytest.mark.parametrize("alias", ["symlink", "hardlink", "same"])
def test_plot_cannot_replace_input_scene(tmp_path, capsys, alias):
    scene = tmp_path / ("bench.png" if alias == "same" else "bench.yaml")
    text = yaml.safe_dump(dict(sources=[gaussian(.5, rays=200)], elements=[det(100)]))
    scene.write_text(text)
    output = tmp_path / "plot.png"
    if alias == "symlink":
        output.symlink_to(scene)
    elif alias == "hardlink":
        output.hardlink_to(scene)
    else:
        output = scene
    for args in (["trace", str(scene)], ["beam", str(scene), "det"], ["optimize", str(scene)]):
        assert main([*args, "--png", str(output)]) == 2
        assert "PNG" in json.loads(capsys.readouterr().out)["error"]
    with capsys.disabled():
        result = call("beam_profile", dict(scene_path=str(scene), detector="det", png_path=str(output)))
        assert result.is_error and "PNG" in result.content[0].text
    assert scene.read_text() == text


def test_partial_render_does_not_replace_existing_plot(tmp_path):
    plot = tmp_path / "out.png"
    plot.write_bytes(b"previous plot")

    def interrupted(path, **kwargs):
        path.write_bytes(b"partial plot")
        raise OSError("disk full")

    plt, fig = Mock(), Mock()
    fig.savefig.side_effect = interrupted
    with pytest.raises(SceneError, match="disk full"):
        render._save_figure(plt, fig, plot)
    plt.close.assert_called_once_with(fig)
    assert plot.read_bytes() == b"previous plot" and list(tmp_path.iterdir()) == [plot]
