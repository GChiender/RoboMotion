import unittest
import numpy as np
from s2r_jointloop.ramp import Ramp


class TestRamp(unittest.TestCase):
    def test_first_only(self):
        target=np.zeros((16,6))
        target[-4:,4:]=[5,60]
        h=Ramp(12)
        wanted=[5,5,5,8,12,12,5,8]
        for x,k in zip([0,0,.1,0,0,0,.02,0],wanted):
            out=h.apply([x,0,0],target)
            self.assertTrue((out[-4:,4]==k).all())
            self.assertTrue((out[-4:,5]==60).all())
            self.assertTrue((out[:-4]==target[:-4]).all())
            self.assertTrue((target[-4:,4]==5).all())

    def test_fail_closed(self):
        h=Ramp(12)
        h.apply([1,0,0],np.ones((16,6)))
        with self.assertRaises(ValueError):h.apply([0,0,0],np.ones((16,6)))

    def test_different_finish_times(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from s2r_jointloop.ramp import match
        with TemporaryDirectory() as d:
            a,b=Path(d)/'a',Path(d)/'b'
            a.mkdir();b.mkdir()
            for i,j in ((3,4),(5,3)):
                for folder,n,k in [(a,i,12),(b,j,8)]:
                    u=np.zeros((n,16,6))
                    u[1,-4:,4]=k
                    np.savez(folder/'trace.npz',mit=u,plant=np.zeros((n,45)),command=np.zeros((n,3)))
                self.assertEqual(match(a,b),20)
