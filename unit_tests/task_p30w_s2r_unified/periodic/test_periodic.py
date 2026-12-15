import unittest
from s2r_unified.periodic import breaks
class TestPeriodic(unittest.TestCase):
    def test_rollover(self):
        self.assertEqual(breaks([198,199,0,1,3,7]),[4,5])

    def test_disconnected_not_pooled(self):
        import numpy as np
        from s2r_unified.periodic import epochs
        a=np.array([[11,4],[12,5],[8,10],[9,11]])
        self.assertEqual([x[:,0].tolist() for x in epochs(a,[(0,6),(10,13)])],[[11,12],[8,9]])

    def test_windows(self):
        import numpy as np
        from s2r_unified.periodic import MS,around
        a=np.array([[0,0],[2,2],[30,3],[31,15],[32,16],[100,54]])*MS
        self.assertEqual(around(a,3*MS),(2,3))

    def test_packet_breaks(self):
        self.assertEqual(breaks([0,1,2,3,3,4]),[4])
        with self.assertRaises(ValueError):
            breaks([199,200,1])

    def test_gap_beyond_bounds(self):
        import numpy as np
        from s2r_unified.periodic import epochs,around
        a=np.array([[1,4],[2,5],[3,6]])
        self.assertEqual(around(a,10**9),(None,None))
        with self.assertRaises(ValueError):
            epochs(a,[(0,5),(6,8)])

    def test_exact_cutoff_and_prediction(self):
        import numpy as np
        from s2r_unified.periodic import MS,PERIOD,scan
        time=np.array([0,10*MS,21*MS,21*MS+PERIOD-11*MS,21*MS+PERIOD])
        self.assertEqual(scan(time,10),[2,3,4])
        self.assertEqual(PERIOD,146760000000)
