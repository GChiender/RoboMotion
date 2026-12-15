import unittest
from s2r_transfer.pose_gap_check import elapsed


class Expiration(unittest.TestCase):
    def test_receipt_boundaries(self):
        times = [60000,180000]
        self.assertEqual(elapsed(times,0),0)
        self.assertEqual(elapsed(times,59980),59980)
        self.assertEqual(elapsed(times,60000),0)
        self.assertEqual(elapsed(times,120000),60000)
        self.assertEqual(elapsed(times,180000),0)

    def test_mask(self):
        from s2r_transfer.pose_gap_check import schedule_mask
        self.assertEqual(schedule_mask('single',15000),[3000,6000,12000,15000])
        self.assertEqual(schedule_mask('long',14999),[3000])
        self.assertEqual(schedule_mask('every2',11999),[6000])

    def test_noise_sequence(self):
        from s2r_transfer.pose_drift import Stream
        from s2r_transfer.pose_gap import keep
        import numpy as np
        q=np.array([1.,2.,.6,1.,0.,0.,0.])
        first=Stream(102,True)
        second=Stream(102,True)
        for minute in range(1,6):
            ref = first.anchor(q,minute*3000)
            observed = second.anchor(q,minute*3000)
            if keep('single',minute):
                np.testing.assert_array_equal(ref,observed)
