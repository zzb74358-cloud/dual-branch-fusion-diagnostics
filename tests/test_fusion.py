import math
import unittest

import numpy as np

from dbd.fusion import (
    alpha_star,
    curvature,
    dilution_average,
    gamma_metrics,
    gdn,
    mse_curve,
)


class TestFusion(unittest.TestCase):
    def test_alpha_star_minimises_parabola(self):
        a, b, c = 1.0, 0.8, 0.3
        astar = alpha_star(a, b, c)
        grid = np.linspace(0.0, 1.0, 2001)
        curve = np.array([mse_curve(x, a, b, c) for x in grid])
        self.assertTrue(np.isclose(curve.min(), mse_curve(astar, a, b, c), atol=1e-8))
        self.assertTrue(0.0 <= astar <= 1.0)
        self.assertGreater(curvature(a, b, c), 0)

    def test_alpha_star_nan_for_concave_parabola(self):
        self.assertTrue(math.isnan(alpha_star(1.0, 1.0, 1.5)))

    def test_gdn_definitions(self):
        out = gdn(best_endpoint_mse=0.9, fusion_mse=0.4,
                  endpoint_a0=0.9, endpoint_a1=1.0,
                  indep_a=0.44, indep_b=0.38)
        self.assertTrue(np.isclose(out["G"], 0.5))
        self.assertTrue(np.isclose(out["D"], dilution_average(0.9, 1.0, 0.44, 0.38)))
        self.assertTrue(np.isclose(out["N"], out["G"] - out["D"]))
        self.assertTrue(np.isclose(out["fusion_vs_best_indep"], 0.4 - 0.38))

    def test_gamma_formula_matches_direct_moments(self):
        rng = np.random.default_rng(3)
        e_a = rng.normal(size=5000)
        e_b = 0.4 * e_a + rng.normal(size=5000)
        a = float(np.mean(e_a ** 2))
        b = float(np.mean(e_b ** 2))
        c = float(np.mean(e_a * e_b))
        m_a = float(np.mean(e_a))
        m_b = float(np.mean(e_b))

        got = gamma_metrics(a, b, c, m_a, m_b, centered=False)
        var_r = (a + b + 2 * c) / 4.0
        var_d = (a + b - 2 * c) / 4.0
        self.assertTrue(np.isclose(got["gamma"], math.sqrt(var_r / var_d)))
        self.assertEqual(got["shared_at_g1"], var_r > var_d)
        self.assertEqual(got["shared_at_g05"], var_r > 0.25 * var_d)

        centered = gamma_metrics(a, b, c, m_a, m_b, centered=True)
        vr = var_r - ((m_a + m_b) / 2.0) ** 2
        vd = var_d - ((m_a - m_b) / 2.0) ** 2
        self.assertTrue(np.isclose(centered["gamma"], math.sqrt(vr / vd)))


if __name__ == "__main__":
    unittest.main()