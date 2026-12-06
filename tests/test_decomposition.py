import unittest

import numpy as np

from dbd.decomposition import components, decompose, make_pairings, window_stats


class TestDecomposition(unittest.TestCase):
    def test_identities_hold_by_construction(self):
        rng = np.random.default_rng(0)
        e_a = rng.normal(size=(3, 40, 5))
        e_b = rng.normal(size=(3, 40, 5))

        c = components(window_stats(e_a, e_b))

        self.assertTrue(np.isclose(c["var_Vf"], c["var_eA"] - c["varU_A"]))
        self.assertTrue(np.isclose(c["var_Vg"], c["var_eB"] - c["varU_B"]))
        self.assertTrue(np.isclose(c["cov_VfVg"], c["cov_AB"] - c["cov_UAB"]))
        self.assertTrue(np.isclose(c["cov_AB"], c["cov_UAB"] + c["cov_VfVg"]))

    def test_bootstrap_brackets_point_estimate(self):
        rng = np.random.default_rng(1)
        e_a = rng.normal(size=(3, 30, 4))
        e_b = rng.normal(size=(3, 30, 4))
        c = decompose(e_a, e_b, n_boot=50, seed=7)

        lo, hi = c["varU_A_ci95"]
        self.assertLessEqual(lo, hi)
        self.assertLessEqual(lo, c["varU_A"])
        self.assertLessEqual(c["varU_A"], hi)

    def test_pairings(self):
        self.assertEqual(make_pairings(3, "same"), [[0, 1, 2]])
        others = make_pairings(3, "other")
        self.assertEqual(len(others), 5)
        self.assertNotIn([0, 1, 2], others)
        self.assertTrue(all(sorted(p) == [0, 1, 2] for p in others))

    def test_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            window_stats(np.zeros((2, 5)), np.zeros((2, 5)))
        with self.assertRaises(ValueError):
            window_stats(np.zeros((1, 5, 2)), np.zeros((1, 5, 2)))
        with self.assertRaises(ValueError):
            make_pairings(3, "nope")


if __name__ == "__main__":
    unittest.main()