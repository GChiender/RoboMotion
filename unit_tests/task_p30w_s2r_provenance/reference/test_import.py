import unittest
from s2r_provenance.reference_import import Clock,updates,match
M=1000000
def row(i):
    return dict(seq=i,sample_ns=i*10*M,generated_ns=i*10*M+M,send_ns=i*10*M+2*M,host_rx_mono_ns=i*10*M+3*M,x_m=1,y_m=1,yaw_deg=0,valid=1)
def txt(r):return {k:str(v) for k,v in r.items()}
class Integration(unittest.TestCase):
    def setUp(self):
        self.clock=Clock([(0,0,0,0),(M,M,M,M)],0)
        self.records=[row(i) for i in (1,2,3)]
        self.f=dict(host_rx_mono_ns=35*M,board_unix_ns=31*M,imu_board_ns=30*M,imu_index_status='matched')
        self.e=dict(board_unix_ns=31*M,exposure_board_ns=31*M,error_ns=0)
    def outcome(self):
        events=updates([txt(r) for r in self.records],self.clock,0)
        return match(self.f,self.e,events,self.clock,dict(imu_error_ns=0))
    def test_ok(self):
        self.assertEqual(self.outcome()['issue'],'bounded')
        self.assertEqual(self.outcome()['seq'],3)
    def test_jitter(self):
        self.f['imu_index_status']='matched_host_jitter'
        self.assertEqual(self.outcome()['issue'],'imu_unverified')
    def test_gap(self):
        self.records[-1]['seq']=5
        self.assertEqual(self.outcome()['issue'],'seq_gap')
    def test_held(self):
        self.records[-1]['sample_ns']=20*M
        self.assertEqual(self.outcome()['issue'],'frozen_sample')
    def test_held_generation(self):
        self.records[-1].update(sample_ns=20*M+1,generated_ns=21*M)
        self.assertEqual(self.outcome()['issue'],'frozen_generation')
    def test_raw_after_sync(self):
        class DifferentBound:
            def project(self,t,h):return (t+int(h>=33*M),0)
        self.records[-1]['sample_ns']=20*M
        self.clock=DifferentBound()
        self.assertEqual(self.outcome()['issue'],'frozen_sample')
    def test_stale(self):
        self.f['host_rx_mono_ns']=281*M+1
        self.assertEqual(self.outcome()['issue'],'frame_stale')
    def test_no_angle(self):
        self.records[-1]['yaw_deg']=float('nan')
        self.assertEqual(self.outcome()['issue'],'invalid_pose')
