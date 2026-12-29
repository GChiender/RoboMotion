import unittest
from pair_transients import verify, verify_drift
from review import BASE, load_trace, rows
from guard_review import detail, ident, data


class TwoWindows(unittest.TestCase):
    def test_both_conventions_reconstruct_without_tolerance(self):
        d = load_trace(BASE / "local_traces/opposite_nominal.npz")
        r = rows(BASE / "local_traces/cases.csv")[0]
        b = detail(data(BASE / "near_combination"))[ident(r)]
        self.assertNotEqual(b["drift_after_1500_deg"], r["drift_after_1500_deg"])
        verify_drift(d, b, r)
        with self.assertRaises(ValueError):
            verify_drift(d, b, {**r, "drift_after_1500_deg": b["drift_after_1500_deg"]})
        with self.assertRaises(ValueError):
            verify_drift(d, {**b, "drift_after_1500_deg": r["drift_after_1500_deg"]}, r)
