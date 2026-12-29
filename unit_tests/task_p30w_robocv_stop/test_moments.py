"""Only a new zero triggered in the matching window can be attributed to an entry."""

import unittest
from moments import clip, measure

MS = 1_000_000


class TestMoment(unittest.TestCase):
    def test_two_views_kept_and_clock_rebased_only_once(self):
        data = [
            (
                i * 50 * MS,
                dict(
                    sequence=i // 2,
                    camera="video2" if i % 2 == 0 else "video0",
                    sha256=str(i),
                ),
                b"",
                None,
            )
            for i in range(35)
        ]
        z = clip(data, "video0", 6)
        self.assertIn(("video2", 6), [(m["camera"], m["sequence"]) for _, m, _, _ in z])
        self.assertEqual(z[0][0], 0)
        self.assertEqual(z[0][1]["sha256"], "4")
        self.assertEqual(z[-1][1]["sha256"], "27")
        self.assertEqual(z[-1][0], 1150 * MS)

    def test_prior_veto_cannot_measure_entry(self):
        x = measure(
            camera="video0",
            first_cam="video2",
            first_target=110 * MS,
            partial=120 * MS,
            body=320 * MS,
            call=130 * MS,
            person=True,
        )
        self.assertEqual(x["outcome"], "prior")
        self.assertIsNone(x["body_call_ms"])
        y = measure(
            camera="video0",
            first_cam="video2",
            first_target=160 * MS,
            partial=120 * MS,
            body=320 * MS,
            call=170 * MS,
            person=True,
        )
        self.assertEqual(y["outcome"], "other_view")
        z = measure(
            camera="video0",
            first_cam="video0",
            first_target=320 * MS,
            partial=120 * MS,
            body=320 * MS,
            call=360 * MS,
            person=True,
        )
        self.assertEqual((z["partial_call_ms"], z["body_call_ms"]), (240, 40))
        q = measure(
            camera="video0",
            first_cam=None,
            first_target=None,
            partial=120 * MS,
            body=320 * MS,
            call=180 * MS,
            person=False,
        )
        self.assertEqual(q["outcome"], "no_visual_zero")
