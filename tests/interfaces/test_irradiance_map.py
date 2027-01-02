"""A geometric detector map has the same pixels from the command line and the MCP server."""

import json
from pathlib import Path

import pytest
from physics_bench import call, gaussian, monitor

from optomech import scene_from_dict, trace
from optomech.cli import main
from optomech.scene import SceneError
from optomech.view.shared.render import beam_hits

PLATE = Path(__file__).parents[2] / "examples/plates/splitter.yaml"


def test_trace_native_grid(tmp_path, capsys):
    png = tmp_path / "sensor.png"
    args = ["trace", str(PLATE.parents[1] / "cage_stack.yaml"), "--irradiance", "sensor", str(png)]
    assert main(args) == 0
    image = json.loads(capsys.readouterr().out)["detectors"]["sensor"]["irradiance"]
    assert image["size_px"] == [649, 487]  # 4.8 x 3.6 mm in 7.4 um pixels, the last one partly on the sensor
    assert image["power"] == pytest.approx(0.99**5 * 0.995**2)  # five mirrors, two coated lens faces
    original = png.read_bytes()
    assert original[16:24] == (649).to_bytes(4, "big") + (487).to_bytes(4, "big")
    assert main(args) == 2
    assert png.read_bytes() == original


def test_map_and_image(tmp_path, capsys):
    png = tmp_path / "plate.png"
    args = ["irradiance", str(PLATE), "transmitted", "--source", "blue", "--wavelength-nm", "486.1",
            "--bins", "16", "8", "--size-mm", "2", "1", "--center-mm", "1.6", "0", "--rays", "512"]
    assert main([*args, "--png", str(png)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result.pop("png") == str(png)
    original = png.read_bytes()
    assert original.startswith(bytes.fromhex("89504e470d0a1a0a"))
    assert result["binned_power"] == pytest.approx(0.9 * 0.995)
    assert len(result["irradiance_per_mm2"]) == 8
    assert main([*args, "--png", str(png)]) == 2
    assert "new writable" in capsys.readouterr().out
    assert png.read_bytes() == original
    with capsys.disabled():
        options = dict(scene_path=str(PLATE), detector="transmitted", source="blue", wavelength_nm=486.1,
                       bins=[16, 8], size_mm=[2, 1], center_mm=[1.6, 0], rays=512)
        assert call("detector_irradiance", options).structured_content == result
        assert call("detector_irradiance", {**options, "bins": [0, 5]}).is_error


def test_mixed_monitor_beam_requires_direction():
    mirror = dict(name="mirror", type="mirror", position=[20, 0, 0], axis=[-1, 0, 0], diameter=30)
    for direction in ("both", "forward", "backward"):
        scene = scene_from_dict(dict(sources=[gaussian(0.5, rays=256)],
                                     elements=[dict(monitor(10), direction=direction), mirror]))
        result = trace(scene, wave=True)
        if direction == "both":
            with pytest.raises(SceneError, match="back.*direction: forward"):
                beam_hits(scene, result, "back")
        else:
            assert beam_hits(scene, result, "back")["power"].sum() == pytest.approx(1)


def test_select_monitor_direction_before_field_trace(tmp_path, capsys):
    import yaml

    mirror = dict(name="mirror", type="mirror", position=[20, 0, 0], axis=[-1, 0, 0], diameter=30)
    data = dict(sources=[gaussian(.5, rays=256)], elements=[monitor(10), mirror])
    path = tmp_path / "monitor.yaml"
    path.write_text(yaml.safe_dump(data))
    original = scene_from_dict(data)
    forward = original.with_direction("back", "forward")
    assert original.elements[0].surfaces[0].monitor_direction == "both"
    with pytest.raises(SceneError, match="only forward"):
        forward.with_direction("back", "backward")
    assert main(["beam", str(path), "back"]) == 2
    assert "--direction" in capsys.readouterr().out
    for direction in ("forward", "backward"):
        assert main(["beam", str(path), "back", "--direction", direction]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["direction"] == direction
        assert result["power"] == pytest.approx(1.)
        assert "beam_diameter_mm" in result["wave"]
        with capsys.disabled():
            out = call("beam_profile", dict(detector="back", scene_path=str(path), direction=direction))
        assert out.structured_content == result


def test_sensor_pixel_cli_matches_mcp(tmp_path, capsys):
    import yaml
    from physics_bench import CHIEF_ONLY

    cam = dict(name="camera", part="CS165MU/M", position=[100, 0, 0], axis=[1, 0, 0])
    path = tmp_path / "camera.yaml"
    path.write_text(yaml.safe_dump(dict(sources=[CHIEF_ONLY], elements=[cam])))
    assert main(["irradiance", str(path), "camera", "--pixel-roi", "720", "540", "3", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["pixel_roi"] == [720, 540, 3, 2]
    assert report["binned_power"] == 1
    with capsys.disabled():
        result = call("detector_irradiance", dict(scene_path=str(path), detector="camera", pixel_roi=[720, 540, 3, 2]))
    assert result.structured_content == report


def test_beam_requires_selection_even_if_only_one_source_has_a_field(tmp_path, capsys):
    import yaml
    from physics_bench import CHIEF_ONLY, det

    scene = {"sources": [dict(CHIEF_ONLY, name="guide", power=0.75), gaussian(0.5, rays=256, power=0.25)],
             "elements": [det(50)]}
    path = tmp_path / "two.yaml"
    path.write_text(yaml.safe_dump(scene))
    args = ["beam", str(path), "det"]
    assert main(args) == 2
    assert "--source" in capsys.readouterr().out
    assert main([*args, "--source", "guide"]) == 2
    assert "no traced field" in capsys.readouterr().out
    assert main([*args, "--source", "src"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["power"] == 0.25 and result["wave"]["beamlets"] == 256
    with capsys.disabled():
        options = dict(detector="det", scene_path=str(path))
        assert call("beam_profile", options).is_error
        assert call("beam_profile", dict(options, source="src")).structured_content == result


def test_beam_counts_a_source_without_beamlets_only_if_it_carries_power():
    from physics_bench import det

    scene = scene_from_dict({"sources": [gaussian(.5, rays=200), gaussian(.5, rays=256, name="other")],
                             "elements": [det(50)]})
    result = trace(scene, wave=True)
    hits = result.detector_hits["det"]
    other = hits["beam_source"] == 1
    hits["beam_source"][other] = -2
    with pytest.raises(SceneError, match="--source"):
        beam_hits(scene, result, "det")
    hits["power"][other] = 0
    selected = beam_hits(scene, result, "det")
    assert (selected["beam_source"] == 0).all()
    assert selected["power"].sum() == pytest.approx(1)


def test_beam_png_and_report_share_the_fringe_power_and_one_fiber_fit(tmp_path, capsys, monkeypatch):
    import yaml
    from matplotlib.figure import Figure
    from physics_bench import _michelson_data

    from optomech.wave import paraxial

    data = _michelson_data(back=False)
    data["elements"][-1]["mode_field_diameter"] = 1.0
    scene = tmp_path / "bright.yaml"
    scene.write_text(yaml.safe_dump(data))
    png = tmp_path / "beam.png"
    titles, fits = [], []
    suptitle, compute = Figure.suptitle, paraxial.path_couplings

    def record_title(self, title, **kwargs):
        titles.append(title)
        return suptitle(self, title, **kwargs)

    def count_fit(hits):
        fits.append(len(hits["power"]))
        return compute(hits)

    monkeypatch.setattr(Figure, "suptitle", record_title)
    monkeypatch.setattr(paraxial, "path_couplings", count_fit)
    assert main(["beam", str(scene), "out", "--png", str(png)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ray_power"] == pytest.approx(0.5)
    assert result["power"] == result["wave"]["port_power"] == pytest.approx(1.0)
    assert png.exists() and f"port power {result['power']:.4g} " in titles[0]
    assert f"paraxial coupling {result['fiber']['coupling']:.4f}" in titles[0]
    assert len(fits) == 1


def test_dark_port_over_field_budget_has_no_power_estimate_or_image(tmp_path, capsys, monkeypatch):
    import yaml
    from physics_bench import LAM, _michelson_data

    from optomech import wave
    from optomech.analysis import report
    from optomech.view.shared.render import render_beam

    path, png = tmp_path / "dark.yaml", tmp_path / "dark.png"
    data = _michelson_data(back=False, d1=LAM / 4)
    path.write_text(yaml.safe_dump(data))
    args = ["beam", str(path), "out"]
    # Two arms, two polarization copies and 200 rays. Lower the limit for the same trace.
    monkeypatch.setattr(report, "MAX_BEAMLETS", 800)
    assert main(args) == 0
    port = json.loads(capsys.readouterr().out)
    assert port["power"] == pytest.approx(0, abs=1e-6)
    assert port["ray_power"] == pytest.approx(0.5)

    monkeypatch.setattr(report, "MAX_BEAMLETS", 799)
    monkeypatch.setattr(wave, "moments", lambda *a, **kw: pytest.fail("summed an over-budget field"))
    assert main(args) == 0
    skipped = json.loads(capsys.readouterr().out)
    assert skipped["power"] is None and skipped["ray_power"] == port["ray_power"]
    assert "800 beamlets" in skipped["wave"]["skipped"]
    assert main([*args, "--png", str(png)]) == 2
    assert "800 beamlets" in json.loads(capsys.readouterr().out)["error"]
    with capsys.disabled():
        options = dict(detector="out", scene_path=str(path))
        assert call("beam_profile", options).structured_content == skipped
        refused = call("beam_profile", dict(options, png_path=str(png)))
        assert refused.is_error and "800 beamlets" in refused.content[0].text
    # The viewer renders directly, without passing a report.
    scene = scene_from_dict(data)
    hits = beam_hits(scene, trace(scene), "out")
    with pytest.raises(SceneError, match="800 beamlets"):
        render_beam(scene, hits, "out", png)
    assert not png.exists()


def test_backward_profile_plots_the_waist_on_the_positive_axis(tmp_path, monkeypatch):
    import numpy as np

    from optomech.view.shared import render

    src = gaussian(0.04, rays=500, position=[10, 0, 0], axis=[-1, 0, 0])
    scene = scene_from_dict({"sources": [src], "elements": [monitor(0)]})
    hits = beam_hits(scene, trace(scene), "back")

    def inspect(plt, fig, path):
        ax = fig.axes[1]
        z, radius = ax.lines[0].get_data()
        assert z[np.argmin(radius)] == pytest.approx(10_000, abs=1)
        image = ax.images[0].get_array()
        assert z[np.argmin(np.sum(image, axis=0))] == pytest.approx(10_000, abs=1)
        plt.close(fig)
        return path

    monkeypatch.setattr(render, "_save_figure", inspect)
    render.render_beam(scene, hits, "back", tmp_path / "back.png")


def test_directional_beam_and_irradiance_keep_full_trace_polarization():
    import math

    from physics_bench import window

    from optomech.analysis.pupil import sample_pupil
    from optomech.view.shared.irradiance import detector_image
    from optomech.view.shared.render import beam_report

    # Successive bare faces at Brewster incidence discriminate between tracking s/p light
    # and averaging their powers independently at each face.
    plate = window(1.5, yaw=math.degrees(math.atan(1.5)), thickness=1)
    mirror = dict(name="M", type="mirror", position=[80, 0, 0], axis=[-1, 0, 0], diameter=30)
    scene = scene_from_dict(dict(sources=[gaussian(.5, rays=200)], elements=[plate, monitor(65), mirror]))
    full = trace(scene)
    assert full.unpolarized_interference == {"src": ["back"]}
    hits = full.detector_hits["back"]
    for direction in ("forward", "backward"):
        rows = (hits["dir"][:, 2] > 0) == (direction == "forward")
        expected = hits["power"][rows].sum()
        selected = scene.with_direction("back", direction)
        res = trace(selected)
        assert res.unpolarized_interference == full.unpolarized_interference
        assert res.detector_hits["back"]["power"] == pytest.approx(hits["power"][rows])
        beam = beam_report(beam_hits(selected, res, "back"), res, "back", None)
        image = detector_image(scene, "back", direction=direction, bins=(8, 8), size_mm=(10, 10))
        assert beam["power"] == pytest.approx(expected, abs=1e-6)
        assert image["selected_power"] == pytest.approx(expected, abs=1e-12)
    # A scalar diffraction calculation actually configures a one-way pupil.
    pupil = scene.with_direction("back", "forward", configure=True)
    result = trace(pupil)
    assert not result.unpolarized_interference
    assert sample_pupil(pupil, result, "back", source="src", width_mm=4, samples=64).metadata["ray_power"] > 0


def test_beam_cli_and_mcp_explain_the_selected_beams_resolution(tmp_path, capsys):
    import yaml
    from physics_bench import spherically_aberrated_fibre

    from optomech import summarize

    elements, source = spherically_aberrated_fibre(0.5, 250)
    data = {"elements": elements, "sources": [source]}
    path = tmp_path / "aberrated.yaml"
    path.write_text(yaml.safe_dump(data))
    scene = scene_from_dict(data)
    report = summarize(scene, trace(scene), collisions="primitives")
    assert main(["beam", str(path), "fibre"]) == 0
    result = json.loads(capsys.readouterr().out)
    needed = result["wave"]["rays_needed"]
    msg, = [s for s in report["diagnostics"] if "phase error" in s]
    assert msg in result["diagnostics"] and f"rays: {needed}" in msg
    with capsys.disabled():
        options = dict(detector="fibre", scene_path=str(path))
        assert call("beam_profile", options).structured_content == result


def test_beam_reports_missing_and_degenerate_beamlets_for_the_selected_source():
    from physics_bench import det

    from optomech.view.shared.render import beam_report

    scene = scene_from_dict({"sources": [gaussian(.5, rays=200), gaussian(.5, rays=200, name="other")],
                             "elements": [det(50)]})
    result = trace(scene)
    hits = result.detector_hits["det"]
    lost = (hits["beam_source"] == 1) & (hits["ray"] < 210)
    hits["beam_source"][lost] = -2
    hits["beam_singular"][lost] = True
    notes = list(result.notes)
    report = beam_report(beam_hits(scene, result, "det", "other"), result, "det", "other")
    assert any("has no beamlet" in m for m in report["diagnostics"])
    assert any("matrix is degenerate" in m for m in report["diagnostics"])
    assert result.notes == notes
    assert beam_report(beam_hits(scene, result, "det", "src"), result, "det", "src")["diagnostics"] == notes
