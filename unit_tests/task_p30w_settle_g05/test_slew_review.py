import unittest
import numpy as np
from slew_review import released, report, attention


class Samples(unittest.TestCase):
    def test_trigger(self):
        steps = np.zeros((81, 16))
        steps[40, 0] = 130
        steps[48, 3] = 7
        steps[41, 9] = -5.0
        info = released(steps)
        self.assertEqual(info["release_jump"], 7.0)
        self.assertEqual(info["release_axis"], 3)
        self.assertEqual(info["release_hip"], 7.0)
        self.assertEqual(info["release_calf"], 5.0)
        self.assertEqual(info["release_wheel"], 0.0)
        with self.assertRaises(ValueError):
            released(steps[:-1])
        with self.assertRaises(ValueError):
            steps[0] = np.nan
            released(steps)

    def test_pairing(self):
        with self.assertRaises(ValueError):
            report([])
        with self.assertRaises(ValueError):
            report([dict(case=0, mu=0.7, n=0, sign=0, mode="zero")] * 5400)

    def test_independent_extreme(self):
        p = dict(case=1, mu=0.5, issue=0)
        ref = [
            dict(
                p,
                **{
                    key: 2.0
                    for key in (
                        "after_load",
                        "after_jump",
                        "release_jump",
                        "error",
                        "peak_rate",
                        "after_rl_mean",
                    )
                },
            ),
            dict(
                p,
                case=2,
                **{
                    key: 3.0
                    for key in (
                        "after_load",
                        "after_jump",
                        "release_jump",
                        "error",
                        "peak_rate",
                        "after_rl_mean",
                    )
                },
            ),
        ]
        ids = attention(ref)
        self.assertEqual(ids, {(2, 0.5)})
        ref[0]["issue"] = 1
        self.assertEqual(attention(ref), {(1, 0.5), (2, 0.5)})
