import numpy as np
import pytest

from heat_threshold import advance, bisect_transition, dirichlet_amplification, grid_experiment


def test_bracket_rejects_missing_or_nonfinite_transition():
    with pytest.raises(ValueError):
        bisect_transition(lambda _: -1.0)
    with pytest.raises(ValueError):
        bisect_transition(lambda _: np.nan)
    low, high = bisect_transition(lambda r: r - 0.503)
    assert low <= 0.503 <= high and high - low < 1e-12


def test_full_stepper_matches_each_dense_column_on_odd_grid():
    n, r = 7, 0.51
    identity = np.eye(n - 1)
    assembled = np.column_stack([advance(n, v, r)[1] for v in identity])
    np.testing.assert_allclose(assembled, dirichlet_amplification(n, r), atol=1e-15)


def test_finite_grid_spectrum_and_positive_pulse_have_different_limits():
    summary, probes = grid_experiment(8)
    assert summary["passed"]
    assert abs(summary["r_modal_measured"] - 0.51978306494829) < 2e-12
    assert abs(summary["r_positivity_measured"] - 0.5) < 2e-12
    narrow_gap = next(p for p in probes if p["probe"] == "stable_negative_pulse")
    assert narrow_gap["spectral_radius"] < 1
    assert narrow_gap["negative_nodes"] == 1
    assert narrow_gap["pulse_center"] < 0
    assert abs(narrow_gap["amplitude_final"]) < 1


def test_fixed_diffusion_number_changes_stability_across_grids():
    for n, grows in [(8, False), (32, True)]:
        _, probes = grid_experiment(n)
        fixed = next(p for p in probes if p["probe"] == "fixed_051")
        assert fixed["mode_grows"] == grows
        assert (abs(fixed["amplitude_final"]) > 1) == grows
