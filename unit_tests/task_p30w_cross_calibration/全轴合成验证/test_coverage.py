"""Operator evidence must contain a distinct, independently observed input delay for every P30W axis."""
import csv
import json
import os
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("P30W_CHECK_DIR", HERE))
TRUTH = ROOT / "fixtures/truth.json"
VALIDATION = Path(os.environ.get("P30W_CHECK_REPORT", ROOT / "验证"))
NAMES = {f"{side}_{part}_joint" for side in ("FL", "RL", "FR", "RR")
         for part in ("hip", "thigh", "calf", "foot")}


def read(path):
    return json.loads(path.read_text())


class FullAxisValidation(unittest.TestCase):
    def test_truth_covers_all_sixteen_with_distinct_positive_delays(self):
        truth = read(TRUTH)
        self.assertEqual(set(truth["changed_axes"]), NAMES)
        values = {p["delay_ms"] for p in truth["changed_axes"].values()}
        self.assertEqual(len(values), 16)
        self.assertGreater(min(values), 0)

    def test_independent_heldout_action_reports_all_measured_responses(self):
        profile = read(VALIDATION / "profile.json")
        report = read(VALIDATION / "report.json")
        train_ids = {row["id"] for row in profile["training_sessions"]}
        self.assertEqual(len(train_ids), 1)
        self.assertEqual(len(report["holdout_sessions"]), 1)
        self.assertTrue(train_ids.isdisjoint(report["holdout_sessions"]))
        self.assertEqual(report["source_kind"], "synthetic")
        self.assertEqual(report["status"], "compared")
        with (VALIDATION / "per_joint.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({r["joint"] for r in rows}, NAMES)
        self.assertEqual(len(rows), 16)
        for row in rows:
            with self.subTest(axis=row["joint"]):
                self.assertGreaterEqual(int(row["release_count"]), 2)
                self.assertGreaterEqual(int(row["real_estimated"]), 2)
                self.assertIsNotNone(float(row["real_delay_median_ms"]))
                for model in ("factory", "calibrated"):
                    self.assertGreaterEqual(float(row[model + "_q_rmse_rad"]), 0)
                    self.assertGreaterEqual(float(row[model + "_dq_rmse_rad_s"]), 0)


if __name__ == "__main__":
    unittest.main()
