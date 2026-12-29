import unittest
import numpy as np


class TestWindows(unittest.TestCase):
    def test_select(self):
        from transition_data import build

        charts, axes = build()
        self.assertEqual(list(charts), ["D02", "D04", "D05", "D06", "D07"])
        self.assertEqual(len(axes), 5 * 4 * 2 * 16)
        a = charts["D06"]
        self.assertEqual(a["off"], 502)
        self.assertEqual(a["n"], 582)
        self.assertEqual(charts["D02"]["off"], 18)
        self.assertEqual(len(a["real"]["q"]), 16)
        self.assertIn("v037", a)
        self.assertNotIn("v036", a)
        self.assertNotIn("v037", charts["D02"])
        r = next(
            i
            for i in axes
            if i["window"] == "D06"
            and i["model"] == "v037"
            and i["stage"] == "release"
            and i["axis"] == "RR_foot_joint"
        )
        e = np.array(a["v037"]["q"][15]) - np.array(a["real"]["q"][15])
        self.assertAlmostEqual(
            r["rmse"], np.sqrt((e[a["off"] :] ** 2).mean()), places=5
        )

    def test_static(self):
        from transition_data import page

        s = page()
        self.assertNotIn("https://", s)
        self.assertNotIn("fetch(", s)
        self.assertIn("Content-Security-Policy", s)
        self.assertIn("D06", s)
        self.assertIn("v037", s)
