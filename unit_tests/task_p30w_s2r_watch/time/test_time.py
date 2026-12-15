from unittest import TestCase
from s2r_watch import time_bound as tm
class Limits(TestCase):
    def test_reception(self):
        self.assertEqual(tm.cut([3,6],[5,11],6,10),1)
    def test_later_board(self):
        self.assertEqual(tm.cut([3,7],[5,11],6,11),1)
    def test_boundary(self):
        self.assertEqual(tm.cut([3,7],[5,11],7,11),2)
    def test_shape(self):
        with self.assertRaises(ValueError):tm.cut([1],[],1,1)

import numpy as np
from s2r_watch.time_burst import phase
from s2r_watch.time_budget import bound
from s2r_watch.time_join import maps
from itertools import product

class History(TestCase):
    def setUp(self):
        self.x=np.array([0,1,tm.WIDTH-1,tm.WIDTH,tm.WIDTH+1],dtype='i8')
        self.y=self.x+10
    def test_first_short(self):
        self.assertIsNone(tm.history([(self.x[2:],self.y[2:])],tm.WIDTH,tm.WIDTH+90))
    def test_second_short(self):
        self.assertIsNone(tm.history([(self.x[:2],self.y[:2])],tm.WIDTH,tm.WIDTH+90))
    def test_empty(self):
        self.assertIsNone(tm.history([],tm.WIDTH,tm.WIDTH+20))
    def test_future_not_read(self):
        x,y=tm.history([(self.x,self.y)],tm.WIDTH,tm.WIDTH+9)
        np.testing.assert_array_equal(x,self.x[:3])
        np.testing.assert_array_equal(y,self.y[:3])
    def test_join(self):
        x,y=tm.history([(self.x,self.y),(self.x+1,self.y+1)],tm.WIDTH,tm.WIDTH+10)
        np.testing.assert_array_equal(x,np.sort(np.r_[self.x[:4],self.x[:3]+1]))
        self.assertTrue(np.all(y-x==10))
    def test_stale_path(self):
        self.assertIsNone(tm.history([(self.x,self.y),(self.x+21*tm.MS,self.y+21*tm.MS)],tm.WIDTH,tm.WIDTH+10))

class Bound(TestCase):
    def test_single(self):
        self.assertEqual(tm.band(np.array([10]),np.array([100]),20,0),(0,110,110))
    def test_slew_both_signs(self):
        x=np.array([0,1000])
        self.assertEqual(tm.band(x,np.array([10,1018]),1000,5000),(3,1018,1015))
        self.assertEqual(tm.band(x,np.array([18,1010]),1000,5000),(3,1013,1010))
    def test_history_conflict(self):
        # At t=100 the two individual projected intervals overlap, but at 0 and 1
        # their required clock offsets change faster than allowed.
        result=tm.band(np.array([0,1]),np.array([100,111]),100,100000)
        self.assertLess(result[1],result[2])
        self.assertIsNone(tm.project(result,9))
        self.assertIsNotNone(tm.project(result,10))
    def test_ties(self):
        result=tm.band(np.array([7,7]),np.array([10,21]),7,50000)
        self.assertEqual(result[0],11)
        self.assertEqual(tm.project(result,11),(10,10))
    def test_cap(self):
        self.assertIsNone(tm.project(None,75))
        self.assertIsNone(tm.project((20,30,10),19))
        self.assertEqual(tm.project((20,30,10),20),(10,10))
        self.assertEqual(tm.project((20,30,10),21),(9,10))
    def test_large_epoch(self):
        t=1700000000000000000
        x=t+np.array([0,1000,2000],dtype='i8')
        y=np.array([300,1300,2301],dtype='i8')
        self.assertEqual(tm.band(x,y,t+2000,0),(1,2301,2300))
    def test_no_history(self):
        self.assertIsNone(bound(dict(events=0),5000,20))
    def test_against_all_pairs(self):
        for ppm in [0,5000,50000]:
            for diff in product([-10,0,20,200],repeat=4):
                x=np.array([0,2,81,230],dtype='i8')
                y=x+np.array(diff)+2000
                result=tm.band(x,y,900,ppm)
                low=max((abs(int(diff[i])-int(diff[j]))*tm.PPM-ppm*abs(int(x[j]-x[i])))
                       for i in range(4) for j in range(4))
                self.assertEqual(result[0],(low+tm.PPM-1)//tm.PPM)
    def test_invalid(self):
        for x,y,t in [([2,1],[3,4],5),([0,9],[1,12],5),([0,2],[1],5),([0],[1],tm.WIDTH+1)]:
            with self.assertRaises(ValueError):tm.band(np.array(x),np.array(y),t,1000)
    def test_guard(self):
        self.assertEqual(tm.guarded(200*tm.MS,[(0,20),(0,20)],[1,2]),200*tm.MS)
        self.assertEqual(tm.guarded(300*tm.MS,[(0,20),(10,30)],[1,2]),250*tm.MS-2)
        self.assertIsNone(tm.guarded(300*tm.MS,[(0,20),None],[1,2]))
    def test_rate_domain(self):
        for ppm in [-1,1.2,tm.PPM]:
            with self.assertRaises(ValueError):tm.band(np.array([0]),np.array([0]),0,ppm)

class ClockBins(TestCase):
    def test_boundary(self):
        k,a=phase(np.array([0,100,200]),np.array([-1,0,1,99,100,199,200,201]))
        np.testing.assert_array_equal(a,[-1,0,1,99,0,99,-1,-1])
    def test_rewind(self):
        with self.assertRaises(ValueError):phase(np.array([0,0,200]),np.array([1]))
    def test_elapsed(self):
        def sample(i):
            return dict(camera='video0',seq=i,v4l2_ns=i*100,board_basis_ns=300+i,
                rolling_ns=10-2*i,stamp_ns=310+i*99,rx_after_mapping_ns=7+3*i,rx_ns=317+i*102,
                host_wall_ns=800+i*100,host_basis_ns=483-i*2)
        item,=maps([sample(i) for i in range(47)])
        self.assertEqual(item['change_ns'],-46)
        self.assertEqual(item['raw_vs_v4l2_ns'],92)

class Adjacent(TestCase):
    def test_previous_expiry(self):
        import csv
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from s2r_watch.time_budget import spans
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'期限.csv').write_text("ppm,original_ns,guarded_ns\n50000,100,90\n50000,300,280\n50000,400,\n")
            cells=[dict(rx_ns=rx,stamp_ns=0,short_minus_original_ns=shift,source='imu',anchor_age_ns=4)
                   for rx,shift in [(80,4),(90,6),(104,0),(103,0),(300,0),(297,0)]]
            spans(d,cells)
            with (d/'相邻.csv').open(encoding='utf-8-sig') as f:a,b=csv.DictReader(f)
            self.assertEqual((a['slack_ns'],a['history_sensitive'],a['guarded_slack_ns']),('-4','1','-14'))
            self.assertEqual((b['late'],b['history_sensitive'],b['guarded_slack_ns']),('0','0','-20'))
