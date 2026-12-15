import unittest
from s2r_blind import clock_limit as c
M=c.MS
class Limits(unittest.TestCase):
    def test_phase_quantized(self):
        self.assertEqual(c.ceiling([125*M,225*M],[250*M,350*M],0),15*M)
    def test_ttl_transition(self):
        self.assertEqual(c.ceiling([125*M,230*M],[250*M,350*M],10*M),20*M)
        self.assertEqual(c.ceiling([125*M,230*M],[250*M,350*M],10*M+1),1)
    def test_last_tick_held(self):
        self.assertEqual(c.ceiling([180*M],[250*M],0),40*M)
    def test_jitter(self):
        z=c.limits([124*M,226*M],[250*M,350*M])
        self.assertEqual((z['best_ns'],z['worst_ns']),(24*M,4*M+1))
    def test_order(self):
        for args in [([],[]),([0],[1,2]),([1,2],[2,1]),([0,-1],[1,2]),([1,1],[3,4]),([True],[2])]:
            with self.assertRaises(ValueError):c.limits(*args)
    def test_negative(self):
        self.assertLess(c.limits([124*M,251*M],[250*M,350*M])['best_ns'],0)
    def test_closed_faults(self):
        self.assertEqual(c.faults_in([10,11,12,13,14],11,13),3)
        self.assertEqual(c.faults_in([10,14],11,13),0)
        with self.assertRaises(ValueError):c.faults_in([],11,10)

from s2r_blind import clock_probe as p
from s2r_blind.clock_shift import elapsed

class Screen(unittest.TestCase):
    def test_early_reject(self):
        base=dict(early=[],alarm=0,broken=0,tip=0,invalid='',stamp_ns=1,expiry_ns=8)
        self.assertFalse(any(p.reject([base],[]).values()))
        for k in ('tip','alarm','broken','invalid'):
            self.assertTrue(any(p.reject([dict(base,**{k:1})],[]).values()))
        self.assertEqual(p.reject([base],[1,8])['faults'],2)
    def pair(self):
        frame=dict(stamp_ns=0,dequeue_ns=100*M,host_ns=130*M,refs=dict(
            imu=dict(host_ns=50*M,age_ns=0,previous_host_gap_ns=M)),invalid=[],uncertainty_ns=0)
        row=dict(stamp_ns=0,conversion_ns=0,ready_ns=145*M,received_ns=130*M,invalid=[],
                 early=[],alarm=False,people_risk=False,strict_links=True,skew_ns=0,seq=1)
        return row,frame
    def test_late_link(self):
        r,f=self.pair()
        f['refs']['imu']['host_ns']=130*M+1
        with self.assertRaises(ValueError):p.sample(r,[f,f])
    def test_queue_must_wait_for_link(self):
        r,f=self.pair()
        f['refs']['imu']['host_ns']=110*M
        self.assertEqual(p.sample(r,[f,f])['dq_ns'],110*M)
    def test_sync(self):
        r,f=self.pair()
        self.assertFalse(p.sample(dict(r,skew_ns=10*M),[f,f])['invalid'])
        self.assertEqual(p.sample(dict(r,skew_ns=10*M+1),[f,f])['invalid'],'sync')
    def test_clock_reversal(self):
        r,f=self.pair()
        with self.assertRaises(ValueError):p.sample(dict(r,ready_ns=129*M),[f,f])
    def test_elapsed_sign(self):
        def frame(t,host):
            return dict(v4l2_ns=t,board_ns=t+1000,dequeue_ns=15,host_ns=host+31,stamp_ns=host,
                       refs={k:dict(stamp_ns=t,host_ns=host)for k in ('imu','state','target')})
        result=elapsed(frame(100,300),frame(210,400))
        self.assertEqual(result['change_ns'],-10)
        self.assertEqual(result['imu_board_ns'],110)
        self.assertEqual(result['state_rx_ns'],100)
        self.assertIsNone(result['host_wall_ns'])

class Probe(unittest.TestCase):
    def setUp(self):
        view=dict(alarm=False,near=False,uncertain=False)
        self.rows=[dict(seq=i,stamp_ns=i*100*M,conversion_ns=0,early=[],alarm=False,people_risk=False,
                         strict_links=True,views=[view,view],invalid=[])for i in range(p.N)]
        self.start=[r['stamp_ns']+125*M for r in self.rows]
        self.ends=[r['stamp_ns']+250*M for r in self.rows]
    def test_accept(self):
        self.assertTrue(p.trial(self.rows,self.start,15*M,0))
    def test_reject(self):
        self.assertFalse(p.trial(self.rows,self.start,15*M+1,0))
    def test_witness(self):
        self.assertEqual(p.verify((self.rows,self.start,self.ends,c.limits(self.start,self.ends))),4)
    def test_timing_surprise(self):
        self.rows[6]['invalid']=['invalid']
        self.assertFalse(p.trial(self.rows,self.start,15*M,0))
    def test_alert(self):
        self.rows[4]['alarm']=True
        with self.assertRaises(ValueError):p.trial(self.rows,self.start,0,0)
    def test_backlog(self):
        with self.assertRaises(ValueError):p.trial(self.rows,self.start,100*M+1,0)
    def test_too_short(self):
        with self.assertRaises(ValueError):p.trial(self.rows[:-1],self.start[:-1],0,0)
    def test_no_negative(self):
        with self.assertRaises(ValueError):p.trial(self.rows,self.start,-1,0)
