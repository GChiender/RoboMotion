import unittest
from queue_coverage import compare, analyze
from delay_check import CONDITIONS
from itertools import product


def sample():
    return [
        dict(
            case=f"new-{i + 1:05d}",
            scope="new",
            label=label,
            sign=-1,
            mu=mu,
            r=1.3,
            n=152,
            g=4,
            m=23,
            fail=0,
            first_error=0.1,
            short_error=0.2,
            error=0.3,
            late_error=0.4,
            angle_fail=0,
            pass1=1,
        )
        for i, (mu, label) in enumerate(product([0.54, 0.66, 0.79, 0.87], CONDITIONS))
    ]


class PairedExecution(unittest.TestCase):
    def test_one_of_32_is_enough(self):
        d = sample()
        d[13].update(late_error=-2.001, pass1=0, fail=1, angle_fail=1)
        s, f, q = compare(d)
        self.assertEqual(
            (s["passes"], s["passes1"], s["pairs"], s["passes_nominal"]), (0, 0, 4, 1)
        )
        self.assertEqual(
            (s["masked_pairs"], s["masked_movements"], s["late_only"]), (1, 1, 1)
        )
        self.assertEqual(f[0]["nominal"], d[8]["case"])
        self.assertEqual(f[0]["first_failure"], "10")
        self.assertEqual(f[0]["peak_abs"], 2.001)
        self.assertEqual(q[0]["worst_id"], d[13]["case"])

    def test_nominal_failure_counted_once(self):
        d = sample()
        d[16].update(error=2.4, fail=1, angle_fail=1, pass1=0)
        d[18].update(short_error=2.2, fail=1, angle_fail=1, pass1=0)
        s, f, q = compare(d)
        self.assertEqual(
            (
                s["passes_nominal"],
                s["failed_pairs"],
                s["masked_pairs"],
                s["masked_movements"],
            ),
            (0, 1, 0, 0),
        )
        self.assertEqual([r["first_failure"] for r in f], ["4", "1.5"])
        self.assertEqual(q[0]["violations"], 2)

    def test_other_rejection_does_not_become_angle(self):
        d = sample()
        d[4].update(fail=1, pass1=0)
        s, f, _ = compare(d)
        self.assertEqual(f[0]["first_failure"], "other")
        self.assertEqual(s["late_only"], 0)
        self.assertEqual(s["passes"], 0)

    def test_missing_repeated_mispaired_or_inconsistent(self):
        d = sample()
        for a in [
            d[:-1],
            d[:-1] + [d[0]],
            d[:-1] + [dict(d[-1], r=-1.3)],
            d[:-1] + [dict(d[-1], late_error=-2.001)],
            d[:-1] + [dict(d[-1], mu=0.85)],
            d[:-1] + [dict(d[-1], scope="extra")],
        ]:
            with self.assertRaises(ValueError):
                compare(a)
        with self.assertRaises(ValueError):
            analyze(d)
