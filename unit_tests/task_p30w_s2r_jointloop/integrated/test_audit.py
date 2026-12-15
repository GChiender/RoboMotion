import unittest
import numpy as np
from s2r_jointloop import audit,slice as sl


class Audit(unittest.TestCase):
    def test_2s(self):
        a=np.ones(105,bool)
        self.assertTrue(audit.confirm(a,a,100))
        self.assertFalse(audit.confirm(a,a,99))
        self.assertFalse(audit.confirm(a,a,105))
        for j in (0,86,100):
            b=a.copy();b[j]=False
            self.assertFalse(audit.confirm(a,b,100))
            self.assertFalse(audit.confirm(b,a,100))

    def test_pending(self):
        # Alert on the fourth pair arrives 29ms before its designated tick.
        p=np.array([[3,0,-20,31,1,1],[3,1,-24,1,2,0],[4,0,0,12,0,1]])
        self.assertEqual(audit.pending(p,5).tolist(),[False,False,True,True,False])

    def test_clips(self):
        f=[dict(camera='video0',seq=i,refs={'imu':{'chunk':1+i//4}}) for i in range(7)]
        self.assertEqual(sl.centers(f),{1:2,2:5})
        self.assertEqual(sl.centers(f+[dict(f[0],camera='video2')]),{1:2,2:5})
