import unittest
import numpy as np
from s2r_contactfit import brake,settle
class Prefix(unittest.TestCase):
    def test_prefix(self):
        raw={}
        for k in ('imu','target','state'):
            raw[k]=np.arange(50)
            raw[k+'_board_ns']=np.arange(50)
        got=brake.prefix(raw,30)
        for k in raw:
            raw[k][:]=-2
            np.testing.assert_array_equal(got[k],np.arange(10,30))
    def test_valid_health(self):
        times=np.arange(5,dtype=np.int64)*2000000
        imu=np.zeros((5,10));imu[:,9]=1.
        q=np.zeros((5,16,8));q[:,:,5]=4096
        h=dict(imu=imu,imu_board_ns=times,state=q,state_board_ns=times)
        self.assertEqual(brake.observation(h,8_000_000,np.arange(16))[2:],(2_000_000,2_000_000))
        q[3,12,6]=1
        with self.assertRaises(ValueError):brake.observation(h,8_000_000,np.arange(16))
        q[3,12,6]=0;imu[3,9]=0
        with self.assertRaises(ValueError):brake.observation(h,8_000_000,np.arange(16))
    def test_no_after(self):
        h={k+j:np.arange(8) for k in ('state','target','imu') for j in ('','_board_ns')}
        with self.assertRaisesRegex(ValueError,'prefix only'):
            brake.forecast(None,h,7,None,None,0,None,100)
    def test_unsafe(self):
        v=np.zeros((3,42));v[:,2]=.6;v[:,3]=1
        self.assertEqual(settle.hazard(v,0)['unstable'],0)
        v[2,2]=.24
        self.assertEqual(settle.hazard(v,0)['unstable'],1)
        v[2,2]=.6;v[0,3:5]=.7071
        self.assertEqual(settle.hazard(v,0)['unstable'],1)
    def test_corrupt_receipt(self):
        from s2r_contactfit.audit import mirror
        with self.assertRaises(ValueError):
            mirror('P01',[{'action':'A-gpt:x'}],[{'action':'B-hybrid:x','method':'base','cohort':'seen','site':'P01'}])
        with self.assertRaises(ValueError):mirror('P01',[{}],[])
