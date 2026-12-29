import unittest
import numpy as np
from cross_sections import changes, mix, settings, bounds, attribution, no_future


class ClockwiseExample(unittest.TestCase):
    def test_cells_and_times(self):
        self.assertEqual(len(settings()), 24)
        self.assertTrue(all(k[0] == 155 for k in settings()))
        self.assertEqual(bounds(316), (0, 223, 241, 246, 316))
        with self.assertRaises(ValueError):
            bounds(90)
        t = {
            f: dict(
                mit=np.full((316, 16, 6), f),
                active=np.full((316, 16, 6), f),
                seq=np.ones(251),
                accepted=np.ones(93),
            )
            for f in (1, 4)
        }
        m = mix(t, 5)
        self.assertEqual(
            m["mit"][:, 0, 0].tolist(), [4] * 223 + [1] * 18 + [4] * 5 + [1] * 70
        )
        self.assertTrue(np.array_equal(m["active"], m["mit"]))
        for bad in (-1, 32, 1.5):
            with self.assertRaises(ValueError):
                mix(t, bad)
        t[4]["accepted"][0] = 3
        with self.assertRaises(ValueError):
            mix(t, 7)

    def test_average_and_interactions(self):
        w = np.array([-1, 2, 0.5, 4, 16.0])
        a = np.array([sum(w[i] for i in range(5) if j & (1 << i)) for j in range(32)])
        np.testing.assert_allclose(changes(a)[0], w)
        b = a + [4 if i & 3 == 3 else 0 for i in range(32)]
        np.testing.assert_allclose(changes(b)[0], w + [2, 2, 0, 0, 0])
        r = attribution(b)
        self.assertEqual(r["owner"], "solver")
        self.assertAlmostEqual(r["delta"], sum(w) + 4)
        self.assertEqual(r["prefix_mixed"], 1)
        for bad in (a[:-1], np.full(32, np.nan)):
            with self.assertRaises(ValueError):
                changes(bad)

    def test_late_commands_never_change_the_past(self):
        a = [
            dict(mask=i, zero_sha=str(i & 19), at100_sha=str(i & 23)) for i in range(32)
        ]
        no_future(a)
        for k in ("zero_sha", "at100_sha"):
            b = a[:31] + [dict(a[-1], **{k: "other"})]
            with self.assertRaises(ValueError):
                no_future(b)
        with self.assertRaises(ValueError):
            no_future(a[::-1])
