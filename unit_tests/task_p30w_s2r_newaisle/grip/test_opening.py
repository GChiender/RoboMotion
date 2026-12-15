"""Coverage at the right boundary of the raw target stream."""
import unittest
import numpy as np
from s2r_newaisle.grip_run import MS,STEP,start_events

class TimingTest(unittest.TestCase):
    def setUp(self):
        grid=np.arange(0,400*MS,STEP)
        tx=np.arange(0,400*MS,2*MS)
        u=np.zeros((len(tx),16,6))
        u[:,:,4]=np.where(tx[:,None]<160*MS,5,3)
        velocity=np.zeros((len(tx),16))
        velocity[tx>=176*MS,-4:]=.1
        raw=dict(send_ns=tx,raw_target_send_ns=tx,raw_target=u,dq=velocity)
        z=dict(history=np.zeros((len(grid),42)),tick=tx[::5],mit=u[::5])
        z['history'][grid>=176*MS,38:]=.1
        self.z=z
        self.raw=raw
        self.args=('G4',0.,100*MS,301*MS,raw,np.arange(16),grid,z)
    def test_G4_odd_last_clock_preserves_kd(self):
        v,b=start_events(*self.args)
        self.assertEqual(b,(158*MS,160*MS))
        self.assertEqual([e['screen'] for e in v],['within']*4)
    def test_G4_gap_returns_unknown(self):
        self.raw['raw_target_send_ns']=self.raw['raw_target_send_ns'][:-60]
        self.raw['raw_target']=self.raw['raw_target'][:-60]
        v,b=start_events(*self.args)
        self.assertIsNone(b)
        self.assertEqual([e['screen'] for e in v],['unmatched']*4)
    def test_G4_opposite_sign_excluded(self):
        self.z['history'][:,38:]*=-1
        v,b=start_events(*self.args)
        self.assertEqual([e['screen'] for e in v],['unmatched']*4)
    def test_G4_earlier_motion_remains(self):
        self.z['history'][224:244,38:]=.1
        v,b=start_events(*self.args)
        self.assertEqual([e['sim_ms'] for e in v],[12]*4)
        self.assertEqual([e['sim_phase'] for e in v],['hold']*4)
        self.assertEqual([e['screen'] for e in v],['unmatched']*4)
