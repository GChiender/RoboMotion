import unittest


class TestAudit(unittest.TestCase):
    def test_guard(self):
        from pulse_review import acceptable

        ref = dict(mae=3.0, max_abs=12.0, stop_issues=0, clip_cases=0)
        base = dict(last_deg=15.0, yaw_rmse=8.0)
        good = dict(last_deg=25.0, yaw_rmse=5.0)

        def result(r, s):
            return acceptable(30.0, base, r, dict(v035=ref, v036=s, new_failure=0))

        self.assertTrue(result(good, ref))
        for patch in (
            dict(mae=4.0),
            dict(max_abs=13.0),
            dict(clip_cases=1),
            dict(stop_issues=1),
        ):
            self.assertFalse(result(good, {**ref, **patch}))
        for patch in (dict(last_deg=50.0), dict(yaw_rmse=8.0)):
            self.assertFalse(result({**good, **patch}, ref))

    def test_observations(self):
        from pulse_review import remeasure
        import numpy as np

        report, axes, traces = remeasure()
        self.assertEqual(len(axes), 4 * 16)
        self.assertEqual(len(report["models"]), 4)
        self.assertNotIn("measured", [row["version"] for row in axes])
        self.assertEqual(traces["mit_raw"].shape, (103, 16, 7))
        for k in ("v02", "v031", "v035", "v036"):
            self.assertEqual(traces[k + "_feedback"].shape, (103, 16))
            np.testing.assert_array_equal(
                traces[k + "_accepted"], traces["v02_accepted"]
            )
