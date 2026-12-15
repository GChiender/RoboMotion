import unittest,numpy as np
from s2r_clock.edge_response import onset,turn
from s2r_clock.edge import MS,AXES,TARGET,STATE
class Signals(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(0,180,2,dtype=np.int64)*MS+1_797_010_000_000_000_000
        y=np.zeros((90,16,7));y[:,:,6]=np.arange(90)[:,None]
        y[:,:,5]=60;y[:,3::4,4]=5;y[30:,3::4,4]=3
        y[30:,3::4,1]=.4
        s=np.zeros((90,16,8));s[:,:,5]=4096;s[33:,3::4,1]=.1
        self.w=dict(state=s,target=y,state_fields=STATE,target_fields=TARGET,joint_names=AXES,
             target_send_ns=self.t,target_mono_ns=self.t,state_send_ns=self.t+300000,
             state_mono_ns=self.t+300000)
    def test_two_channels(self):
        z=onset(self.w,30,1)
        self.assertEqual(z[3]['interval_ms'],[4.3,6.3])
        self.assertEqual(z[3]['confirmation_ns'],self.t[35]+300000)
    def test_prior_change(self):
        self.w['target'][20:30,3,2]=.001
        self.assertEqual(onset(self.w,30,1)[3]['status'],'ambiguous_command')
    def test_gap(self):
        self.w['state_send_ns'][30:]+=5*MS
        self.assertEqual(onset(self.w,30,1)[3]['status'],'quality_boundary')
    def test_coupled(self):
        z,aux=turn(self.w,('demo',self.t[29],self.t[75],30,76))
        self.assertTrue(z[3]['observable'])
        self.assertFalse(z[3]['isolated'])
        self.assertEqual(z[3]['same_updates'],4)
    def test_false_start(self):
        self.w['state'][26:30,3,1]=.08
        self.assertEqual(onset(self.w,30,1)[3]['status'],'preexisting_motion')
