import unittest
import numpy as np
from s2r_coasting import inspect_stop as stop


class TestStop(unittest.TestCase):
    def test_branch_cut(self):
        self.assertAlmostEqual(stop.delta(np.deg2rad(-179),np.deg2rad(179)),2)

    def test_last_stop_does_not_start_on_dispatch(self):
        cmd=np.zeros((20,3)); cmd[1,0]=1; cmd[4,2]=-.01
        self.assertEqual(stop.final_zero(cmd),5)
        with self.assertRaises(ValueError): stop.final_zero(np.zeros((20,3)))
        with self.assertRaises(ValueError): stop.final_zero(cmd[:5])

    def test_only_differential(self):
        ff=np.ones((12,4))
        self.assertEqual(stop.differential(ff,1),(None,None))
        ff[2:8,1]+=1
        self.assertEqual(stop.differential(ff,1),(2,8))
        ff[5,1]=1
        with self.assertRaises(ValueError):stop.differential(ff,1)

    def test_timing(self):
        x=np.zeros((8,20));x[:,0]=np.arange(8)*20
        stop.check_clock(x,8)
        x[5,0]+=20
        with self.assertRaises(ValueError):stop.check_clock(x,8)
        x[5,0]-=20;x[2,5]=np.nan
        with self.assertRaises(ValueError):stop.check_clock(x,8)

    def test_inventory(self):
        jobs=list(stop.sources())
        self.assertEqual(len(jobs),9)
        self.assertEqual(len({r['trace'] for r in jobs}),9)
        self.assertTrue(all(r['kind']=='avoid_clear' for r in jobs))

    def test_actual_receipt_before_alarm_after_exposure(self):
        row=next(r for r in stop.sources() if r['site']=='T702' and r['strategy']=='pulse')
        result=stop.analyze(row)['summary']
        self.assertEqual(result['review_ms']-result['receipt_ms'],80)
        self.assertEqual(result['watch_stamp_ms']-result['receipt_ms'],-20)
        self.assertEqual(result['withdraw_ms']-result['receipt_ms'],180)
        self.assertLess(result['watch_change_deg'],5)
        self.assertGreater(result['watch_bound_deg'],5)

    def test_all_map_links(self):
        for row in stop.sources():
            self.assertIn(row['site'],stop.load(row['scene']))

    def test_gyro_timestamp(self):
        obs=np.zeros((2,20));obs[1,0]=20
        sample=np.array([[0.,-5,0,0,0],[20,15,0,0,0]])
        stop.check_gyro(obs,sample)
        sample[0,1]=-10
        with self.assertRaises(ValueError):stop.check_gyro(obs,sample)

    def test_group(self):
        result=stop.gather()
        self.assertEqual(len(result['summary']),9)
        self.assertEqual(len(result['controls']),207)
        self.assertEqual(len(result['unique']),75)
        self.assertEqual(sum(x['alarm']=='rotation' for x in result['scans']),6)
        self.assertTrue(all(x['fr_reverse_ms']==x['zero_ms']+60 for x in result['summary']))

    def test_release_report(self):
        result=stop.gather()
        self.assertIn('撤力后至记录结束',stop.report(result))
        self.assertTrue(all(r['post_withdraw_deg']<-.4 for r in result['summary'] if r['strategy']!='straight'))
