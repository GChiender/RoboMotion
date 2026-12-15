import unittest
from s2r_frameguard.pipe import earlier,slack,split,MS,STEP,TTL

class TestPipe(unittest.TestCase):
    def test_merge(self):
        self.assertEqual(earlier(110,120,[(95,True),(112,False)],1),96)
        self.assertEqual(earlier(None,120,[(90,False),(112,True)],1),113)
    def test_no_false_hint(self):
        self.assertIsNone(earlier(None,120,[(89,False),(112,False)]))
        self.assertIsNone(earlier(None,120,[(90,False),(112,True)],8))
        self.assertEqual(earlier(75,120,[(90,False),(112,True)],1),75)
    def test_bad_clock(self):
        for pair,delay in [([(20,False)],0), ([(90,True),(122,True)],0), ([(90,True),(98,True)],-1)]:
            with self.assertRaises(ValueError):earlier(None,120,pair,delay)
    def test_boundary(self):
        self.assertEqual((TTL,STEP),(250*MS,20*MS))
        self.assertEqual(slack(0,3,230*MS-3,1),0)
        self.assertEqual(slack(0,3,230*MS-2,1),-1)
    def test_lost_pair(self):
        self.assertIsNone(slack(0,3,220*MS,2))
    def test_overlap(self):
        self.assertEqual(split([40,70],90,[35,60],[4,6],45),([44,76],135))
        self.assertEqual(split([40,70],90,[90,72],[4,6],45),([94,78],139))
    def test_negative_duration(self):
        with self.assertRaises(ValueError):split([0,0],0,[2,4],[5,-1],3)


class TestFork(unittest.TestCase):
    def test_joint_cost(self):
        from s2r_frameguard.pipe import lane_limits
        self.assertEqual(lane_limits(0,3,[200*MS,210*MS],1,4*MS),[26*MS-3,16*MS-3])
    def test_sequence_break(self):
        from s2r_frameguard.pipe import lane_limits
        self.assertIsNone(lane_limits(0,3,[200*MS,210*MS],2,0))
    def test_late_lane_visible(self):
        from s2r_frameguard.pipe import lane_limits
        self.assertEqual(lane_limits(0,0,[220*MS,232*MS],1,0),[10*MS,-2*MS])
    def test_invalid_join(self):
        from s2r_frameguard.pipe import lane_limits
        with self.assertRaises(ValueError):lane_limits(0,0,[220*MS],1,1000)


class TestWitness(unittest.TestCase):
    def test_archived_lower_bound(self):
        import csv
        from pathlib import Path
        with (Path(__file__).parent/'正式/时限反例.csv').open(encoding='utf-8-sig') as fp:
            table=list(csv.DictReader(fp))
        self.assertEqual(len(table),8)
        for row in table:
            rate=101 if row['source']=='host_floor_1pct' else 100
            cost=int(row['host_delta_ns'])*100//rate+int(row['prior_exposure_to_witness_dq_ns'])+int(row['uncertainty_ns'])
            self.assertEqual(TTL-cost,int(row['slack_without_tick_ns']))
            self.assertLess(TTL-cost,0)
        target,=[r for r in table if r['epoch']=='D7+' and r['source']=='host_floor_1pct']
        self.assertEqual((target['seq'],target['witness_seq'],target['slack_without_tick_ns']),('2775','2775','-3426338'))
