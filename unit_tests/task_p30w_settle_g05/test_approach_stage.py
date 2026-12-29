import unittest
import approach_stage as st


class VerifySelection(unittest.TestCase):
    def test_screened_choice(self):
        same = dict(fails=0, pass1=13, worst=1.7, relative=1.0, gap=0.8)
        ref = dict(same, relative=3.0, gap=2.0)
        self.assertEqual(st.choose(ref, {"a": same, "b": dict(same, worst=1.6)}), "b")
        self.assertIsNone(st.choose(ref, {"c": ref, "d": dict(same, fails=1)}))
        self.assertEqual(
            st.choose(ref, {"a": same, "b": dict(same, relative=0.99)}), "b"
        )

    def test_disjoint(self):
        self.assertEqual(len(st.keys("development")), 16126)
        self.assertEqual(len(st.keys("screen")), 810)
        self.assertEqual(len(st.keys("fresh")), 5120)
        with self.assertRaises(ValueError):
            st.keys("holdout")

    def test_unchanged_enforcement(self):
        a = dict(gyro=1, final_mit="abc", version="horizon")
        b = dict(
            a, version=st.FIX, initial_fix=-1, projections_joint=0, requests_joint=0
        )
        st.same_if_inactive(a, b)
        with self.assertRaises(ValueError):
            st.same_if_inactive(a, dict(b, final_mit="bad"))
        with self.assertRaises(ValueError):
            st.same_if_inactive(a, dict(b, initial_fix=3))
