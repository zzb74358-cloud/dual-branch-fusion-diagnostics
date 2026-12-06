"""Regression tests against the numbers printed in the paper.

These tests read only the released derived CSVs, so they check that the
shipped data still reproduces the audited table values.
"""
import csv
import statistics as st
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "derived"


def load(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for row in rows:
        rec = {}
        for key, value in row.items():
            text = value.strip()
            if text in ("", "True", "False"):
                rec[key] = None if text == "" else text == "True"
                continue
            try:
                rec[key] = float(text)
            except ValueError:
                rec[key] = text
        out.append(rec)
    return out


class TestPublishedNumbers(unittest.TestCase):
    def test_table_i_structure(self):
        recs = load(DATA / "main/planb_joint_per_config.csv")
        expected = {
            "mixlinear": (21, 23, 0.801, 0.794, 0.046),
            "timemixer": (24, 24, 0.904, 0.912, 0.086),
            "dlinear": (24, 24, 0.973, 0.966, 0.017),
        }
        for arch, (udom_n, valid_n, sa, sb, vf) in expected.items():
            rs = [r for r in recs if r["arch"] == arch]
            valid = [r for r in rs if r["numeric_valid"]]
            udom = [r for r in valid
                    if r["shared_frac_A"] >= 0.3 and r["shared_frac_B"] >= 0.3]
            self.assertEqual(len(valid), valid_n)
            self.assertEqual(len(udom), udom_n)
            self.assertAlmostEqual(st.mean(r["shared_frac_A"] for r in valid), sa, places=3)
            self.assertAlmostEqual(st.mean(r["shared_frac_B"] for r in valid), sb, places=3)
            self.assertAlmostEqual(st.median(r["Vf_frac"] for r in valid), vf, places=3)

    def test_table_iii_mixlinear_etth1(self):
        recs = load(DATA / "supplementary/mixlinear_per_horizon_dilution.csv")
        rs = [r for r in recs if r["dataset"].lower() == "etth1"]
        n = st.mean(r["N"] for r in rs)
        self.assertAlmostEqual(n, 0.002246, places=5)

    def test_gamma_dlinear_test_raw(self):
        rows = load(DATA / "analysis/gamma_summary.csv")
        rec = next(r for r in rows
                   if r["arch"] == "dlinear" and r["split"] == "test"
                   and r["caliber"] == "raw")
        self.assertAlmostEqual(rec["gamma_median"], 0.6253, places=4)
        self.assertEqual(rec["run_flips"], "43/72")
        self.assertEqual(rec["baseline_shared"], "0/72")

    def test_pairing_counts(self):
        expected = {"timemixer": (9, 24), "dlinear": (15, 24), "mixlinear": (13, 24)}
        for arch, (inside, total) in expected.items():
            recs = load(DATA / "analysis" / f"pairing_{arch}_other.csv")
            got = sum(r["rhoV_perm_min"] <= r["rhoV_same"] <= r["rhoV_perm_max"]
                      for r in recs)
            self.assertEqual(len(recs), total)
            self.assertEqual(got, inside)


if __name__ == "__main__":
    unittest.main()