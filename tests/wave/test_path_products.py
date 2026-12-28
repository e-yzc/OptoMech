"""Bounds and reuse of the integrated field reduction."""

import numpy as np
import pytest

from optomech import wave
from optomech.wave import power


def _paths(n):
    # One identical Gaussian per path. Every product is the same, including when every pair is streamed.
    q = np.zeros((n, 2))
    return wave.Beamlets(q, q, np.zeros(n), np.tile(1j * np.eye(2), (n, 1, 1)), np.ones(n, complex), 1.0,
                         np.ones(n), path=np.arange(n))


def test_excess_paths_rejected_before_the_pair_sum(monkeypatch):
    b = _paths(wave.MAX_PATHS + 1)
    monkeypatch.setattr(power, "_pair_sum", lambda *args: pytest.fail("allocated path workspace"))
    with pytest.raises(wave.FieldError, match="paths"):
        wave.port_products(b)


def test_path_workspace_is_bounded_and_shared(monkeypatch):
    n = 64
    b = _paths(n)
    # Enough space for two slices of the path matrix.
    monkeypatch.setattr(power, "PAIR_BUDGET", 2 * n * n * 16)
    sizes = []
    ext = power.backend()
    module, name = (power, "_pair_kernel") if ext is None else (ext, "pair_kernel")
    kernel = getattr(module, name)

    def counted(*args):
        sizes.append(args[19].nbytes)
        kernel(*args)

    monkeypatch.setattr(module, name, counted)
    _, M = wave.port_products(b)
    np.testing.assert_allclose(M, np.pi)
    assert wave._port(b) == pytest.approx(n**2)
    assert wave.held_power(b) == pytest.approx(np.pi * n**2)
    assert wave.visibility({}, [b])[0] == pytest.approx(1.0)
    assert len(sizes) == 1 and sizes[0] <= power.PAIR_BUDGET


def test_dense_cloud_streams_pairs_without_losing_overlap(monkeypatch):
    b = _paths(64)
    # Stream the dense cloud through the wide-beamlet loop rather than materializing all 2016 pairs.
    monkeypatch.setattr(power, "PAIR_BUDGET", 4096)
    i, j, wide, *_ = wave._candidates(b)
    assert not i.size and not j.size and len(wide) == 64
    assert wave.field_power(b) == pytest.approx(64**2 * np.pi)


def test_path_mask_budget_is_checked_before_reduction(monkeypatch):
    from optomech.wave import beamlets
    from optomech.wave.coupling import guided_power

    with pytest.raises(wave.PathBudgetError, match="path masks"):
        wave.check_path_count(1_000_000, 1024)
    monkeypatch.setattr(beamlets, "MAX_MASK_BYTES", 100)
    b = _paths(11)
    hits = {"wavelength_nm": np.ones(11), "mode_radius_mm": np.ones(11), "beam_source": np.zeros(11, int)}
    monkeypatch.setattr(power, "_pair_sum", lambda *a, **kw: pytest.fail("allocated path workspace"))
    for operation in (wave.paths, wave.check_path_budget, wave.port_products,
                      lambda b: wave.total_coupling(hits, [b]), lambda b: guided_power(hits, [b])):
        with pytest.raises(wave.PathBudgetError, match="path masks"):
            operation(b)


def test_in_place_mutation_invalidates_both_power_caches():
    b = _paths(2)
    assert wave.field_power(b) == pytest.approx(4 * np.pi)
    assert wave._port(b) == pytest.approx(4)
    b.c[1] = 1j
    assert wave._port(b) == pytest.approx(2)
    assert wave.field_power(b) == pytest.approx(2 * np.pi)
    b.opl[1] = -np.pi / 2
    assert wave.field_power(b) == pytest.approx(4 * np.pi)
    assert wave._port(b) == pytest.approx(4)
    b.pol = np.eye(2, dtype=complex)
    assert wave._port(b) == pytest.approx(2)
    b.pol[1] = b.pol[0]
    assert wave._port(b) == pytest.approx(4)
    b.weight[1] *= 2
    assert wave.port_products(b)[0] == [1, 0]
    b.path[:] = 1
    assert wave.port_products(b)[1].shape == (1, 1)


@pytest.mark.parametrize("keep", [False, True])
def test_intact_and_split_arms_share_the_same_launch_partition(keep):
    # X and Y have norm squared pi, overlap pi/4. A = X + Y, B = -X, C = -exp(i phi) Y.
    # Orthogonalizing B and C alone leaves an indefinite matrix and gives 756% coupling at cos(phi)=.79.
    # Splitting A consistently leaves only (1 - exp(i phi)) Y. Its overlap with a Y-shaped mode has
    # squared magnitude pi * |1 - exp(i phi)|^2, normalized by (pi + pi/4) * |1 - exp(i phi)|^2.
    from optomech.wave.coupling import guided_power

    phi = np.arccos(0.79)
    b = _paths(4)
    b.q = b.q.copy()
    b.q[[0, 2], 0] = 2 * np.sqrt(np.log(4))
    b.c[:] = [1, 1, -1, -np.exp(1j * phi)]
    b.ray = np.array([0, 1, 0, 1])
    b.path = b.piece = np.array([0, 0, 1, 2])
    b.share = np.full(4, 1.25 * np.pi)
    b.kept = np.full(4, np.pi) if keep else None
    b.weight[:] = 0.125
    hits = {"power": b.weight, "wavelength_nm": np.full(4, 2 * np.pi * 1e6), "mode_radius_mm": np.full(4, np.sqrt(2)),
            "beam_source": np.zeros(4, int), "beam_owner": np.zeros(4, int)}
    assert wave.path_products(b)[1][1, 2] == pytest.approx(np.pi * np.exp(-1j * phi) / 4)
    _, M = wave.port_products(b)
    np.testing.assert_allclose(np.linalg.eigvalsh(M), np.pi * np.array([0, 1, 3]), atol=1e-12)
    port = wave.port_power(hits, [b])[0]
    assert port == pytest.approx((1 - np.cos(phi)) / 4)
    assert np.sum(wave.port_residuals(hits, [b]) ** 2) == pytest.approx(port)
    assert wave.coupling(b, np.sqrt(2)) == pytest.approx(0.8)
    assert wave.total_coupling(hits, [b])[0] == pytest.approx(0.8)
    assert np.sum(wave.coupling_residuals(hits, every=[b]) ** 2) == pytest.approx(0.2)
    assert guided_power(hits, [b])[0] == pytest.approx(0.8 * port)


def test_independently_remapped_pupils_cannot_exceed_unity_coupling():
    from optomech.analysis.report import wave_report
    from optomech.wave.coupling import guided_power

    # Two separate launch regions are remapped onto the same Gaussian mode.
    # Omitting their cross term from the port alone used to give 200% coupling.
    b = _paths(2)
    b.ray = np.arange(2)
    b.piece = b.path.copy()
    b.share = np.full(2, np.pi)
    b.kept = b.share.copy()
    hits = {"power": b.weight, "wavelength_nm": np.full(2, 2 * np.pi * 1e6), "mode_radius_mm": np.full(2, np.sqrt(2)),
            "beam_source": np.zeros(2, int), "beam_owner": np.zeros(2, int), "beam_piece": b.piece,
            "beam_edge": np.ones(2, bool), "beam_share": b.share, "beam_kept": b.kept, "beam_Q": b.Q,
            "beam_c": b.c, "beam_flat": np.ones(2, bool), "opl": b.opl, "x": b.q[:, 0], "y": b.q[:, 1],
            "dir": np.tile([0., 0., 1.], (2, 1)), "ray": b.ray, "path": b.path}
    # Two unit-power paths in one output mode give |1 + exp(i phi)|² at this
    # port. A fibre waist three times as wide takes (2 * 3 / (1 + 3²))².
    for ratio, eta in ((1, 1.), (3, 0.36)):
        hits["mode_radius_mm"][:] = ratio * np.sqrt(2)
        for phase in (0, 2 * np.pi / 3, np.pi):
            b.c[1] = np.exp(1j * phase)
            port = 2 * (1 + np.cos(phase))
            report = wave_report(hits)
            assert report["port_power"] == pytest.approx(port)
            assert report["coupled_power"] == pytest.approx(port * eta)
            if phase != np.pi:
                assert report["coupling"] == pytest.approx(eta)
                assert np.sum(wave.coupling_residuals(hits) ** 2) == pytest.approx(1 - eta)
    b.c[1] = 1
    b.opl[1] = 2 * np.pi
    b.coherence = (2 * np.pi**2 / np.log(2), True)  # Lorentzian, gamma = 1/2
    assert wave.port_power(hits, [b])[0] == pytest.approx(3)
    assert guided_power(hits, [b])[0] == pytest.approx(3 * 0.36)
