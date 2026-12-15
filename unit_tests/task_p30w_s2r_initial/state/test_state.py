import unittest
import numpy as np
from s2r_initial import state as s


class State(unittest.TestCase):
    def test_strict(self):
        self.assertEqual(s.last([10,12,14],14,5),1)
        with self.assertRaises(ValueError):s.last([10,13],10,5)
        with self.assertRaises(ValueError):s.last([10,12],20,4)
        with self.assertRaises(ValueError):s.last([10,10,15],16,5)

    def test_truncate(self):
        d={}
        for k in ('state','target','imu'):
            d[k+'_board_ns']=np.arange(10)
            d[k]=np.arange(10)**2
        before=s.cut(d,5)
        d['imu'][3]=99
        for key in ('state','target','imu'):
            self.assertEqual(before[key].tolist(),[0,1,4,9,16])

    def test_strict_after(self):
        t=np.arange(50)*20_000_000
        self.assertEqual(list(s.window(t,2,60)),[3,4,5])
        with self.assertRaises(ValueError):s.window(t,42,200)

    def test_velocity(self):
        np.testing.assert_equal(s.velocity([1.,-2.,3.],'z'),[0,0,3.])
        np.testing.assert_equal(s.velocity([1.,-2.,3.],'zero'),[0,0,0.])
        with self.assertRaises(ValueError):s.velocity([1.,-2.,3.],'future')

    def test_mit(self):
        y=np.zeros((60,16,7));y[:,:,6]=np.arange(60)[:,None]
        for i in (6,16,26,36,46,56):y[i:,2,0]+=1.
        np.testing.assert_equal(s.updates(y,5),[16,26,36,46,56])
        y[35,0,6]+=1
        with self.assertRaises(ValueError):s.updates(y,5)

    def test_ctrl(self):
        with self.assertRaises(ValueError):s.only_command(dict(imu=0,cmd=1,cmd_board_ns=1))
