import unittest
import numpy as np
from wheel_margin import clip_memory, Reserved, plans
from bounds_trace import intervention
from sensed_return import Sensed
from settle import ROOM
from measure import straight


class WheelRoom(unittest.TestCase):
    def test_trim_only_the_existing_accumulation(self):
        ramp = np.array([-3.0, 3.0, -2.0, 2.0])
        offsets = np.array([9.0, -7.0, 0.0, 0.0])
        self.assertEqual(clip_memory(offsets, ramp, 0.0, 0.7), 0.7)
        v = clip_memory(offsets, ramp, -1.4, -0.8)
        self.assertGreater(v, -0.8)
        self.assertLess(v, 0.0)
        self.assertAlmostEqual(max(abs(offsets + ramp * (-1.4 + 1.8 * v))), ROOM)
        self.assertAlmostEqual(clip_memory(-offsets, ramp, 1.4, 0.8), -v)
        for x, s, p, i in [
            (offsets, ramp, -3.0, -0.02),
            (offsets, ramp, 1.0, float("nan")),
            (offsets, ramp[1:], 0.5, 0.2),
            (offsets, np.zeros(4), 0.1, 0.1),
        ]:
            with self.assertRaises(ValueError):
                clip_memory(x, s, p, i)

    def test_recheck_all_four_failures(self):
        from posture import SupportTurn

        self.assertEqual(len(intervention()), 4)
        for k in intervention():
            with self.subTest(k=k):
                c = SupportTurn()
                a = straight(k, lambda: c)
                self.assertLessEqual(c.fast_prediction, ROOM + 1.0e-10)
                self.assertEqual(
                    (a["quiet500"], a["wheel"], a["clips"], a["pre"], a["ref_change"]),
                    (1, 0, 0, 0, 0),
                )

    def test_no_change_without_intervention(self):
        self.assertEqual(straight(cls=Reserved), straight(cls=Sensed))
        self.assertEqual(len(set(plans("extra"))), 648)
        for label in (
            "distinct",
            "unused",
            "expanded",
            "high",
            "early",
            "low",
            "nominal",
            "seam",
            "nearby",
        ):
            self.assertFalse(set(plans("extra")) & set(plans(label)))
