"""B1 hand calculations, reference self-checks, and Burgers diagnostic regression tests."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from burgers import flux_global_lf, flux_godunov, grid, initial, riemann_steps, run, step
from diagnostics import shock_metrics
from references import characteristic_feet, exact_burgers, self_check_references


class BurgersVerification(unittest.TestCase):
    def test_flux_branches_and_consistency(self):
        for a, b, expected in ((1, 0, 0.5), (1, -1, 0.5), (-1, 1, 0.0), (-1, -0.5, 0.125), (0.5, 1, 0.125), (-0.5, -1, 0.5)):
            self.assertEqual(flux_godunov(a, b), expected)
        self.assertEqual(flux_global_lf(-1, 1, 1), -0.5)
        a = np.linspace(-1, 1, 21)
        assert_allclose(flux_godunov(a, a), 0.5 * a**2)
        assert_allclose(flux_global_lf(a, a, 1), 0.5 * a**2)

    def test_constant_preservation_and_periodic_face(self):
        for method in ("Godunov", "GLF"):
            c = -0.375
            u = np.full(7, c)
            for case, ghost in (("S", None), ("J", (c, c))):
                result, faces = step(u, case, method, 0.25, ghost)
                assert_allclose(result, u, atol=0, rtol=0)
                self.assertEqual(faces[0], faces[-1])
            u = np.linspace(0.8, 1.2, 7)
            new, faces = step(u, "S", method, 0.25)
            self.assertEqual(faces[0], faces[-1])
            self.assertAlmostEqual(float(np.sum(new - u)), 0.0, places=14)

    def test_shock_hand_update_and_boundary_budget(self):
        u = np.array([1.0, 1.0, 0.0, 0.0])
        for method, expected in (("Godunov", [1.0, 1.0, 0.25, 0.0]), ("GLF", [1.0, 0.875, 0.375, 0.0])):
            new, faces = step(u, "J", method, 0.5)
            assert_allclose(new, expected, atol=0, rtol=0)
            self.assertEqual(faces[0], 0.5)
            self.assertEqual(faces[-1], 0.0)
            self.assertEqual(float(np.sum(new - u)), 0.5 * (faces[0] - faces[-1]))
        assert_allclose(u, [1.0, 1.0, 0.0, 0.0], rtol=0, atol=0)

    def test_smooth_cell_reference_and_self_check(self):
        report = self_check_references()
        self.assertLess(report["t0_diff"], 1e-13)
        self.assertLess(report["bisection_residual"], 1e-14)
        self.assertLess(report["periodic_mass_error"], 1e-13)

        edges = grid("S", 97)
        assert_allclose(exact_burgers("S", edges, 0.0), initial("S", edges), atol=3e-14, rtol=0)
        feet = characteristic_feet(edges, 0.25)
        assert_allclose(feet + 0.25 * (1 + 0.2 * np.sin(2 * np.pi * feet)), edges, atol=1e-15, rtol=0)
        self.assertLess(feet[0], 0.0)
        values = exact_burgers("S", edges, 0.25)
        self.assertAlmostEqual(float(np.dot(values, np.diff(edges))), 1.0, places=14)
        nodes, weights = np.polynomial.legendre.leggauss(8)
        for j in (0, 27, 54, 96):
            x = edges[j] + (nodes + 1) * (edges[j + 1] - edges[j]) / 2
            v = 1 + 0.2 * np.sin(2 * np.pi * characteristic_feet(x, 0.25))
            self.assertAlmostEqual(float(values[j]), float(weights @ v / 2), places=12)
        with self.assertRaises(ValueError):
            exact_burgers("S", edges, 1.0)

    def test_riemann_cell_references(self):
        edges = np.array([-0.5, -0.1, 0.3, 0.5])
        assert_allclose(initial("J", edges), [1, 0.25, 0])
        assert_allclose(exact_burgers("J", edges, 0.4), [1, 0.75, 0])
        assert_allclose(exact_burgers("R", edges, 0.0), [-1, 0.5, 1])
        assert_allclose(exact_burgers("R", edges, 0.4), [-0.71875, 0.25, 0.9375])

    def test_history_entropy_and_boundary_sign(self):
        n = 64
        m = riemann_steps(n)
        self.assertEqual(m, 28)
        for case in ("J", "R", "S"):
            final_time = 0.25 if case == "S" else 0.4
            for method in ("Godunov", "GLF"):
                samples, hist = run(case, n, 64 if case == "S" else m, final_time, method, audit=True)
                self.assertLess(max(abs(row["mass_residual"]) for row in hist), 1e-12)
                self.assertLess(max(row["tv_excess"] for row in hist), 1e-12)
                self.assertLess(max(row["extrema_excess"] for row in hist), 1e-12)
                self.assertEqual(len(samples), 1)
                if case == "R":
                    self.assertLess(max(row["entropy_positive_max"] for row in hist), 1e-12)
                    self.assertAlmostEqual(hist[-1]["mass"], 0.0, places=13)
                elif case == "J":
                    self.assertAlmostEqual(hist[-1]["mass"], 1.2, places=13)
                    self.assertAlmostEqual(hist[-1]["boundary_integral"], -0.2, places=13)
                else:
                    self.assertEqual(hist[-1]["boundary_integral"], 0.0)

    def test_control_and_crossings(self):
        edges = grid("J", 64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        result, _ = run("J", 64, 28, 0.4, "nonconservative")
        assert_allclose(result[28], initial("J", edges), rtol=0, atol=0)
        metrics = shock_metrics(centers, result[28])
        self.assertEqual(metrics["crossing_status"], "ok")
        self.assertEqual(metrics["x_shock"], 0.0)
        self.assertAlmostEqual(metrics["width_cells"], 0.8)
        bad = shock_metrics(np.arange(4), [1.0, 0.5, 0.5, 0.0])
        self.assertIn("multiple", bad["crossing_status"])
        self.assertTrue(np.isnan(bad["x_shock"]))

    def test_reference_rk4_and_cfl_guard(self):
        for method in ("Godunov", "GLF"):
            coarse, _ = run("S", 16, 16, 0.25, method, integrator="RK4")
            fine, _ = run("S", 16, 32, 0.25, method, integrator="RK4")
            finer, _ = run("S", 16, 64, 0.25, method, integrator="RK4")
            ratio = np.max(np.abs(fine[32] - coarse[16])) / np.max(np.abs(finer[64] - fine[32]))
            self.assertGreater(ratio, 12)
            self.assertLess(ratio, 20)
        with self.assertRaises(ValueError):
            run("J", 64, 8, 0.4, "GLF")


if __name__ == "__main__":
    unittest.main()
