from last_state import features, observe
from review import BASE, rows
from turning_back import CASES
from guard_review import ident
import numpy as np, unittest


class Visibility(unittest.TestCase):
    def test_projection(self):
        from core_v03.controller import Q_STAND, FORE

        q = np.array(Q_STAND[:4]) + 0.01 * FORE
        h, v = features(q, -0.1 * FORE)
        self.assertAlmostEqual(h, 0.01 * 0.447 / 0.3015)
        self.assertAlmostEqual(v, -0.1 * 0.447 / 0.3015)

    def test_no_change(self):
        r, d = observe(("all_late", CASES[-1]))
        ref = next(
            a
            for a in rows(BASE / "turning_back.csv")
            if a["version"] == "both" and ident(a) == ("all_late", CASES[-1])
        )
        self.assertEqual(r["initial_mit"], ref["initial_mit"])
        self.assertEqual(r["final_mit"], ref["final_mit"])
        self.assertEqual([s["tick"] for s in d], list(range(-30, 500)))
        self.assertAlmostEqual(
            d[30]["yaw_error"], float(ref["release_deg"]) - float(ref["target_deg"])
        )
        self.assertAlmostEqual(
            d[30]["imu_error"], float(ref["imu_release"]) - float(ref["target_deg"])
        )
