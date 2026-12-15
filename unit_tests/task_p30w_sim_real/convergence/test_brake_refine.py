import unittest
import numpy as np
import brake_refine as b


class BrakeTests(unittest.TestCase):
    def test_split(self):
        t0=1797054584122432881
        times=np.array([0,500000,540000,1000000,1500000,1600000],np.int64)+t0
        for x in (500001,540000):
            cut,grid=b.after(times,t0+x,125000)
            self.assertEqual(cut-t0,540000)
            np.testing.assert_array_equal(grid-t0,[0,500000,540000,625000,750000,875000,
                                          1000000,1125000,1250000,1375000,1500000,1600000])
        self.assertRaises(ValueError,b.after,times,t0,125000)
        self.assertRaises(ValueError,b.after,times,times[-1],125000)
        self.assertRaises(ValueError,b.after,times,t0+540000,2000)
        self.assertRaises(ValueError,b.after,times[::-1],t0+540000,125000)

    def test_state(self):
        stamps=np.array([1,2,3,5])
        sample={'t_ns':stamps,'q':np.arange(8.).reshape(4,2)}
        val=b.proof(sample,3)
        sample['q'][3,1]+=1
        self.assertEqual(b.proof(sample,3),val)
        sample['q'][2,1]+=1.e-12
        self.assertNotEqual(b.proof(sample,3),val)
        self.assertRaises(ValueError,b.proof,sample,4)

    def test_drift(self):
        pair=dict(imu_ns=np.array([-5,0,5]),state_ns=np.array([1,3,5]),
                  forces=np.ones((3,10)),contact_ns=np.array([-5,0,5]),
                  mit=np.ones((3,16,6)),tick_ns=np.array([0,2,5]),
                  sim_yaw=np.array([-1.,0.,1.]),sim_wheel=np.ones((3,4)),sim_q=np.ones((3,12)))
        other={key:a.copy() for key,a in pair.items()}
        other['mit'][2,0,0]+=1
        b.check_prefix(pair,other,3)
        other['mit'][1,0,0]+=1
        self.assertRaises(AssertionError,b.check_prefix,pair,other,3)

class Interpolation(unittest.TestCase):
    def test_crossing_packet(self):
        t=np.array([0,4,6,10],np.int64)
        y=np.array([0.,4.,6.,10.])
        def measured(y):
            q=np.radians(y)/2
            quat=np.column_stack([np.zeros((len(t),2)),np.sin(q),np.cos(q)])
            return b.zero_angle(t,quat,5,6)
        self.assertAlmostEqual(measured(y),5.)
        y[-1]=19.
        self.assertAlmostEqual(measured(y),5.)
        self.assertNotEqual(np.interp(5,[0,4,10],[0,4,y[-1]]),5.)
        self.assertRaises(ValueError,b.zero_angle,t,np.ones((4,4)),6,5)
