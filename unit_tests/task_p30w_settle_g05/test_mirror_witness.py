import unittest
from brake_mirror import HERE
from review import rows
from mirror_witness import targets, check_body, tag


class FrequencyProof(unittest.TestCase):
    def test_scoped_paired_selection(self):
        pairs = rows(HERE / "left_00000.csv") + rows(HERE / "right_00000.csv")
        jobs = targets(pairs)
        self.assertGreaterEqual(len(jobs), 4)
        self.assertEqual(len(jobs) % 4, 0)
        for q in list(jobs):
            method, num = q
            self.assertIn(("left", num ^ 1), jobs)
            self.assertIn(("right", num), jobs)
        with self.assertRaises(ValueError):
            targets(pairs[1:])
        with self.assertRaises(ValueError):
            targets(pairs + pairs[:1])

    def test_reconstruction_detects_incomplete_or_tampered_replay(self):
        from mid_times import load_trace, DEST

        x = rows(HERE / "left_00000.csv")[0]
        self.assertEqual(tag(x), ("left", 0))
        trace = load_trace(DEST / "nominal_025_0.5.npz")
        m = check_body(x, trace)
        self.assertAlmostEqual(m["terminal_error"], float(x["error"]))
        for err in [
            dict(trace, body=trace["body"][:-1]),
            dict(trace, accepted=-trace["accepted"]),
        ]:
            with self.assertRaises(ValueError):
                check_body(x, err)
        with self.assertRaises(ValueError):
            check_body(dict(x, main_clock="-2"), trace)
