"""Analytic hand checks independent of the numerical Riemann solver."""
import numpy as np
import pytest

from burgers import flux_godunov
from riemann_suite import (
    CASES,
    FINAL_TIME,
    discontinuity_residuals,
    evolve,
    exact_cell_means,
    midpoint_position,
    stationary_controls,
)


def test_off_grid_moving_jump_coverage():
    edges = [-1.0, -0.3, 0.2, 0.8]
    initial = exact_cell_means(edges, 0.0, -0.1, -0.9, origin=0.1)
    np.testing.assert_allclose(initial, [-0.1, -0.26, -0.9])
    later = exact_cell_means(edges, 0.4, -0.1, -0.9, origin=0.1)
    np.testing.assert_allclose(later, [-0.1, -0.58, -0.9])


def test_fan_crossing_both_edges_in_one_cell():
    values = exact_cell_means([-0.8, -0.2, 0.6, 1.3], 0.4, -0.5, 1.0, origin=0.1)
    expected_avg = (-0.5 * 0.1 + 0.6 * (1 - 0.5) / 2 + 1 * 0.1) / 0.8
    np.testing.assert_allclose(values, [-0.5, expected_avg, 1.0])


@pytest.mark.parametrize("left,right", [(-0.9, -0.1), (0.1, 0.9), (-0.7, 0.4), (0.4, -0.7), (0.8, -0.8), (0.43, 0.43)])
def test_translation_and_reflection_of_cell_averages(left, right):
    edges = np.array([-0.6, -0.33, -0.12, 0.05, 0.41, 0.9])
    u = exact_cell_means(edges, 0.29, left, right, 0.0713)
    shifted = exact_cell_means(edges + 1.7, 0.29, left, right, 1.7713)
    reflected = exact_cell_means(-edges[::-1], 0.29, -right, -left, -0.0713)
    np.testing.assert_allclose(shifted, u, atol=4e-15, rtol=0)
    np.testing.assert_allclose(reflected, -u[::-1], atol=4e-15, rtol=0)


def test_godunov_flux_against_characteristic_trace_on_all_quadrants():
    states = np.linspace(-1.0, 1.0, 17)
    for left in states:
        for right in states:
            if left >= right:
                trace = left if left + right >= 0 else right
            else:
                trace = np.clip(0.0, left, right)
            assert flux_godunov(left, right) == pytest.approx(0.5 * trace**2, abs=1e-14)


def test_rh_conservation_alone_admits_wrong_stationary_expansion():
    expansion, compression = stationary_controls()
    assert abs(expansion["mass_difference"]) < 1e-14
    assert expansion["rh_defect"] == 0
    assert expansion["quadratic_entropy_production"] == pytest.approx(2 / 3)
    assert expansion["k0_entropy_production"] == 1
    assert expansion["l1_error_vs_entropy_solution"] == pytest.approx(FINAL_TIME)
    assert compression["quadratic_entropy_production"] == pytest.approx(-2 / 3)
    assert compression["k0_entropy_production"] == -1
    assert compression["l1_error_vs_entropy_solution"] == 0
    rh, quadratic, _ = discontinuity_residuals(1.0, 0.0, 0.5)
    assert rh == 0 and quadratic == pytest.approx(-1 / 12)


@pytest.mark.parametrize("method", ["Godunov", "GLF"])
def test_left_and_right_shocks_reflect_through_production_step(method):
    positive, _, p = evolve(CASES[0], 64, method)
    negative, _, q = evolve(CASES[1], 64, method)
    np.testing.assert_allclose([r["numerical"] for r in p], [-r["numerical"] for r in q[::-1]], atol=2e-15, rtol=0)
    assert 0.4 < positive["feature_speed_fit"] < 0.6
    assert negative["feature_speed_fit"] == pytest.approx(-positive["feature_speed_fit"])
    assert positive["max_mass_residual"] < 1e-12


def test_midpoint_crossing_refuses_two_or_missing_positions():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    for state in ([0.0, 0.5, 0.5, 1.0], [0.0, 0.7, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]):
        with pytest.raises(ArithmeticError):
            midpoint_position(x, np.asarray(state), 0.0, 1.0)


@pytest.mark.parametrize("edges,t", [([0.0], 1), ([0.0, 1.0, 0.5], 1), ([0.0, np.nan], 1), ([0.0, 1.0], -0.1)])
def test_reject_invalid_reference_inputs(edges, t):
    with pytest.raises(ValueError):
        exact_cell_means(edges, t, 1.0, -1.0)
