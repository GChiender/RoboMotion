import unittest
import numpy as np
from s2r_mapshift.sync_math import GRID
from s2r_mapshift.sync_score import windows,resample,score

class Meter(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(event=e,rear_seq=i,front_seq=i+1) for e in 'AB' for i in range(8)]
    def test_sliding(self):
        self.assertEqual(len(windows(self.rows,3,True)),12)
        self.assertEqual(len(windows(self.rows,3,False)),4)
    def test_gap(self):
        del self.rows[3]
        self.assertEqual(windows(self.rows,4,False),[[3,4,5,6],[7,8,9,10],[11,12,13,14]])
    def test_uncertainty(self):
        c=np.tile((GRID-12.)**2,(22,1))
        ids=[('A',k,k+1) for k in range(22)]
        r=resample(c,ids,12)
        self.assertEqual((r['blocks'],r['low_ms'],r['high_ms']),(3,12,12))
        self.assertAlmostEqual(r['low_gain'],1.)
        self.assertIsNone(resample(c,ids,12,'event')['low_ms'])
    def test_nonuniform(self):
        c=np.tile((GRID+9.)**2,(10,1))
        c[-2:]=(GRID-7.)**2
        ids=[('A' if k<8 else 'B',k,k+1) for k in range(10)]
        r=resample(c,ids,-9,'event')
        self.assertEqual(r['blocks'],2)
        self.assertEqual((r['low_ms'],r['high_ms']),(-9,7))
    def test_shape(self):
        seq=[{'obs':np.zeros((2,3)),'gyro':np.ones((2,len(GRID),3))*[3.,4.,0.]}]
        self.assertEqual(score(seq,0)['rmse'],5.)
    def test_sign(self):
        seq=[{'obs':np.array([[0,0,1],[0,0,3]]),'gyro':np.ones((2,len(GRID),3))*[0.,0.,3.]}]
        self.assertEqual(score(seq,11)['z_bias'],1.)
