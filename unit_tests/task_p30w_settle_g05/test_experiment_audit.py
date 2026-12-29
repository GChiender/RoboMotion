import unittest
import experiment_audit as inspect
from review import rows, BASE
from joint_guard import data


class History(unittest.TestCase):
    def test_decline(self):
        s = inspect.fading_criterion(
            rows(BASE / "observed_stress.csv"), data(BASE / "fading_stress")
        )
        self.assertEqual(s["reserve"], 47)
        self.assertEqual(s["selected"], 2)
        a = rows(BASE / "observed_stress.csv")
        with self.assertRaises(ValueError):
            inspect.fading_criterion(a[:-1], data(BASE / "fading_stress"))
        a[0]["decline_deg"] = "-100"
        with self.assertRaises(ValueError):
            inspect.fading_criterion(a, data(BASE / "fading_stress"))

    def test_angle_results(self):
        d, t = inspect.singles()
        self.assertEqual(d["total"], 864)
        self.assertEqual(d["pass_two"], 864)
        self.assertEqual(d["pass_one"], 48 + 271 + 473)
        self.assertEqual(d["sixty_count"], 208)
        self.assertEqual(d["sixty_within_one"], 208)
        self.assertEqual(len(t["single_misses"]), 7)
        self.assertEqual(len(t["single_local"]), 3)

    def test_explain_change(self):
        a, b, c = [
            data(BASE / (n + "_focus")) for n in ("sustained", "reserve", "fading")
        ]
        r = inspect.gates(a, b, c)
        self.assertEqual(r["selected"]["held"], 1)
        self.assertGreater(r["reserve"]["held"], r["selected"]["held"])
        copy = c[:]
        for i, v in enumerate(c):
            if int(v["area_veto"]):
                copy[i] = dict(v, area_veto="0")
                break
        with self.assertRaises(ValueError):
            inspect.gates(a, b, copy)
