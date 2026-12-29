import unittest


class VerifyIdle(unittest.TestCase):
    def test_compare_delay_without_motion(self):
        from idle_sweep import compare_pause

        for ticks in (74, 75, 76):
            a, b = compare_pause(("step", 1.3, -1, ticks))
            self.assertTrue(b["ok"])
            self.assertEqual(b["expired"], int(ticks >= 75))
            self.assertEqual(a["pause"], ticks)
            self.assertLess(b["rate"], 0.06)
            if ticks < 75:
                self.assertEqual(a["second_deg"], b["second_deg"])

    def test_complete(self):
        from idle_sweep import summary, params

        self.assertEqual(len(set(params())), 672)
        with self.assertRaises(ValueError):
            summary([], [])

    def test_mode_keyword(self):
        from core_v01.__main__ import ZERO, simulate
        from idle_sweep import Observer

        o = Observer()
        simulate([("stationary", "walk", ZERO)] * 4, {}, controller=o)
        self.assertEqual(o.idx, 4)
        self.assertEqual(o.marks, [])
