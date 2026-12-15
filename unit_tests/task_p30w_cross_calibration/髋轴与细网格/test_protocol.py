"""Check that all variants are frozen before scoring and the old result remains reproducible."""
import csv
import json
import os
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "全轴合成验证"
MODES = ("baseline", "hip_fixed", "fine")
NAMES = [f"{side}_{joint}_joint" for side in ("FL", "RL", "FR", "RR")
         for joint in ("hip", "thigh", "calf", "foot")]


def read(path):
    return json.loads(path.read_text())


class ExperimentEvidence(unittest.TestCase):
    def test_previous_fit_did_not_estimate_the_hip_delays(self):
        names = {k for k, p in read(OLD / "验证/profile.json")["parameters"].items() if p["delay_ms"] == 0}
        self.assertEqual(names, {n for n in NAMES if n.endswith("_hip_joint")})

    def test_frozen_variants_are_identical_across_actions_with_pinned_hip_viscosity(self):
        root = Path(os.environ.get("HIP_RESULT_ROOT", HERE / "results"))
        for mode in MODES:
            a = root / "original" / mode
            b = root / "new" / mode
            self.assertTrue((a / "profile.json").exists(),f"missing scored study variant {mode}")
            self.assertEqual((a / "profile.json").read_bytes(),(b / "profile.json").read_bytes())
            profile = read(a / "profile.json")
            self.assertEqual(set(profile["parameters"]),set(NAMES))
            ids = {v["id"] for v in profile["training_sessions"]}
            holdouts = set()
            for folder in (a,b):
                split = read(folder / "split.json")
                self.assertTrue(split["frozen"])
                report = read(folder / "report.json")
                self.assertEqual(report["status"],"compared")
                with (folder / "per_joint.csv").open() as f: rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),16)
                self.assertTrue(all(int(row["real_estimated"]) >= 2 for row in rows))
                self.assertEqual(len(report["holdout_sessions"]),1)
                holdouts.update(report["holdout_sessions"])
            self.assertEqual(len(holdouts),2)
            self.assertTrue(ids.isdisjoint(holdouts))
            if mode in ("hip_fixed","fine"):
                self.assertTrue(all(profile["parameters"][n]["extra_damping_nm_s_rad"] == 0 for n in NAMES if n.endswith("_hip_joint")))
            if mode == "hip_fixed":
                baseline = read(OLD / "验证/profile.json")
                for n in NAMES:
                    if not n.endswith("_hip_joint"):
                        self.assertEqual(profile["parameters"][n], baseline["parameters"][n])
        baseline = root / "original/baseline"
        for name in ("profile.json","per_joint.csv","releases.csv","report.json"):
            self.assertEqual((baseline/name).read_bytes(),(OLD/"验证"/name).read_bytes())


if __name__ == "__main__":
    unittest.main()
