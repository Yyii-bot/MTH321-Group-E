"""Mandatory 4-part heat-equation unit tests plus safety-fuse and roundoff-ratio checks."""
import math
import unittest

import numpy as np

from diagnostics import heat_norms, modal_projection, modal_step_ratio, tridiagonal_backward_residual
from heat import SCHEMES, apply_D, factor_tridiagonal, run_heat
from references import exact_heat, mode_gain, sine_mode


def dense_D(size):
    return np.diag(np.full(size, -2.0)) + np.diag(np.ones(size - 1), 1) + np.diag(np.ones(size - 1), -1)


class TestHeat(unittest.TestCase):
    def test_scaffold_endpoint_and_full_field(self):
        import heat_equation_skeleton as scaffold

        for method in (scaffold.solve_ftcs, scaffold.solve_backward_euler, scaffold.solve_crank_nicolson):
            n, dt, T = 15, 0.0007, 0.0102
            x, u, t = method(n, dt, T)
            self.assertEqual(t, T)
            gain = {
                scaffold.solve_ftcs: "FTCS",
                scaffold.solve_backward_euler: "BE",
                scaffold.solve_crank_nicolson: "CN",
            }[method]
            decay = 4 * (n + 1) ** 2 * np.sin(np.pi / (2 * (n + 1))) ** 2
            full = int(T / dt)
            expected = np.sin(np.pi * x) * mode_gain(gain, dt * decay) ** full * mode_gain(gain, (T - full * dt) * decay)
            np.testing.assert_allclose(u, expected, atol=1e-13, rtol=1e-13)
            np.testing.assert_array_equal(method(n, dt, 0)[1], np.sin(np.pi * x))

    def test_1_zero_boundary_and_small_grids(self):
        """Mandatory Test 1: zero IC stays zero with zero endpoints; N=2 hand calc & N=4 dense match."""
        r = 0.4
        # Explicit hand calculation for N=2 (1 interior node, D=[-2]):
        #   FTCS: (1 - 2r)*u0 = 0.2 * 3.0 = 0.6
        #   BE:   u0 / (1 + 2r) = 3.0 / 1.8 = 5/3
        #   CN:   ((1 - r) / (1 + r)) * u0 = (0.6 / 1.4) * 3.0 = 9/7
        u0_scalar = np.array([3.0])
        hand_expected = {"FTCS": 0.6, "BE": 3.0 / 1.8, "CN": (0.6 / 1.4) * 3.0}
        for scheme, expected_val in hand_expected.items():
            res = run_heat(scheme, 2, 1, u0_scalar, r=r)
            self.assertAlmostEqual(float(res.snapshots[1][0]), expected_val, places=14)
            padded = np.pad(res.snapshots[1], 1)
            self.assertEqual(padded[0], 0.0)
            self.assertEqual(padded[-1], 0.0)

        for N in (2, 4):
            u = np.arange(1.0, N) ** 2
            D = dense_D(N - 1)
            I = np.eye(N - 1)
            np.testing.assert_allclose(apply_D(u), D @ u)
            for scheme in SCHEMES:
                zero = run_heat(scheme, N, 4, np.zeros(N - 1), r=r, save_steps=range(5))
                for state in zero.snapshots.values():
                    np.testing.assert_array_equal(state, np.zeros(N - 1))
                    full_grid = np.pad(state, 1)
                    self.assertEqual(full_grid[0], 0.0)
                    self.assertEqual(full_grid[-1], 0.0)
                ref = {
                    "FTCS": (I + r * D) @ u,
                    "BE": np.linalg.solve(I - r * D, u),
                    "CN": np.linalg.solve(I - 0.5 * r * D, (I + 0.5 * r * D) @ u),
                }[scheme]
                actual = run_heat(scheme, N, 1, u, r=r).snapshots[1]
                np.testing.assert_allclose(actual, ref, atol=1e-14)

    def test_2_tridiagonal_residual_both_backends(self):
        """Mandatory Test 2: normalized backward residual <= 1e-12 & dense agreement (LAPACK + Thomas)."""
        for backend in ("lapack", "thomas"):
            for size in (1, 3, 31):
                for c in (0.2, 0.4, 5.0, 100.0):
                    A = np.eye(size) - c * dense_D(size)
                    solve = factor_tridiagonal(size, c, backend=backend)
                    for b in (np.zeros(size), np.cos(0.3 * np.arange(size))):
                        u = solve(b)
                        rho = tridiagonal_backward_residual(A, u, b)
                        self.assertLessEqual(rho, 1e-12)
                        np.testing.assert_allclose(u, np.linalg.solve(A, b), atol=1e-12)

    def test_3_modal_gains_and_odd_even_signs(self):
        """Mandatory Test 3: N=32, m in {1, 31}, r=0.4, |G_meas - G_theory| <= 1e-10 & odd/even signs."""
        for m in (1, 31):
            phi = sine_mode(32, m)
            q = 4.0 * 0.4 * np.sin(m * np.pi / 64.0) ** 2
            for scheme in SCHEMES:
                gain = mode_gain(scheme, q)
                run = run_heat(scheme, 32, 4, phi, r=0.4, save_steps=range(5))
                for step, u in run.snapshots.items():
                    a = modal_projection(u, phi)
                    self.assertLessEqual(abs(a - gain**step), 1e-10)
                    self.assertEqual(np.sign(a), np.sign(gain**step))

    def test_4_error_norms_and_references(self):
        """Mandatory Test 4: zero self-error; constant error L_inf and interior L2_h match hand values."""
        exact = exact_heat(8, 1 / 16)
        self.assertEqual(heat_norms(exact, exact), (0.0, 0.0))
        l2h, linf = heat_norms(np.full(7, 2.0), np.zeros(7))
        self.assertAlmostEqual(l2h, 2.0 * np.sqrt(7.0 / 8.0), places=14)
        self.assertEqual(linf, 2.0)
        for semidiscrete in (True, False):
            expected = sine_mode(8, 1) + 0.4 * sine_mode(8, 2)
            np.testing.assert_allclose(
                exact_heat(8, 0.0, modes=((1, 1.0), (2, 0.4)), semidiscrete=semidiscrete), expected
            )

    def test_input_validation_and_safety_fuse(self):
        phi = sine_mode(32, 31)
        with self.assertRaises(ValueError):
            run_heat("FTCS", 32, 1, phi, r=0.51)
        with self.assertRaises(ValueError):
            run_heat("FTCS", 32, 1, phi[:-1], r=0.4)
        with self.assertRaises(ValueError):
            run_heat("FTCS", 1, 1, np.zeros(0), r=0.4)
        with self.assertRaises(ValueError):
            run_heat("FTCS", 32, 1, phi, r=0.4, kappa=-1.0)

        stressed = run_heat("FTCS", 32, 20, phi, r=5.0, stress=True, save_steps=range(21))
        self.assertEqual(stressed.status, "cap_exceeded")
        self.assertLess(stressed.last_valid_step, 20)
        self.assertEqual(stressed.stop_step, stressed.last_valid_step + 1)
        self.assertEqual(stressed.stopped_at, stressed.stop_step)
        self.assertLessEqual(np.max(np.abs(stressed.snapshots[stressed.last_valid_step])), 1e6)

        # Even without stress=True, overflow/amplitude explosion is safely caught
        huge = run_heat("FTCS", 4, 1, np.array([2e6, 2e6, 2e6]), r=0.25, stress=False, cap=1e6)
        self.assertEqual(huge.status, "cap_exceeded")
        self.assertEqual(huge.stop_step, 1)

    def test_roundoff_ratio_cutoff(self):
        ratio_ok, status_ok = modal_step_ratio(1.0, -0.818, floor=1e-12)
        self.assertEqual(status_ok, "ok")
        self.assertAlmostEqual(ratio_ok, -0.818)
        ratio_off, status_off = modal_step_ratio(1e-15, 5e-17, floor=1e-12)
        self.assertEqual(status_off, "roundoff_disabled")
        self.assertTrue(math.isnan(ratio_off))


if __name__ == "__main__":
    unittest.main()
