import unittest
from s2r_recovery.budget_core import tick,onsets,adjust
M=1_000_000
class BudgetTest(unittest.TestCase):
    def test_b1_tick(self):
        self.assertEqual(tick(20*M,0),20*M)
        self.assertEqual(tick(20*M+1,0),40*M)
        self.assertEqual(tick(13*M+1,33*M+1),13*M+1)
        self.assertEqual(tick(1,103*M),3*M)
    def test_b2_no_false_onset(self):
        self.assertEqual(onsets([True,True,False,True,True,False,False,True]),[3,7])
        self.assertEqual(onsets([True]*3),[])
    def test_b3_queue(self):
        self.assertEqual(adjust(150,190,200,240,[[210,True,'video2']],80),
                         (222,[[198,True,'video2']]))
    def test_b3_roundup(self):
        self.assertEqual(adjust(100,0,0,2,[[1,False,'video0']],80),
                         (102,[[101,False,'video0']]))
    def test_b3_no_tip(self):
        self.assertEqual(adjust(100,0,300,340,[],100),(140,[]))
    def test_b4_late(self):
        with self.assertRaises(ValueError):adjust(100,0,0,2,[[3,False,'video0']],80)
    def test_b4_future(self):
        with self.assertRaises(ValueError):adjust(100,0,200,210,[[198,False,'video0']],80)
    def test_b5_existing_monitor(self):
        from s2r_async.lease import Fresh
        gate=Fresh()
        for i in range(3):
            now=i*20*M
            r=gate.tick(now,[(i,now,now,0,(0,0),True)])
        self.assertTrue(r['valid'])
        self.assertFalse(gate.tick(60*M,alerts=[(3,False)])['valid'])
        self.assertFalse(gate.tick(80*M,[(3,60*M,80*M,0,(1,0),True)])['valid'])
    def test_b5_existing_latch(self):
        from s2r_async.lease import Fresh
        gate=Fresh()
        gate.tick(0,faults=['imu_rx'])
        for i in range(6):
            now=(i+1)*20*M
            self.assertFalse(gate.tick(now,[(i,now,now,0,(0,0),True)])['valid'])
        self.assertEqual(gate.fault,'imu_rx')
    def test_b6_ceiling(self):
        from s2r_recovery.budget_core import ceiling
        self.assertEqual(ceiling(250*M,210*M),20*M)
        self.assertLess(ceiling(250*M,230*M+1),0)
