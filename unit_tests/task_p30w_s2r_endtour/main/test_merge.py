from unittest import TestCase
from s2r_endtour import merge
class Distinct(TestCase):
    def test_small(self):
        a=dict(site='V708',arm='full',old_complete=1,outcome='complete',complete=2,stations=6,control=0)
        b=dict(a,site='V715',outcome='image_deadline',complete=1,stations=5)
        c=dict(a,site='V726',old_complete=2)
        d=dict(a,arm='legacy',outcome='deferred',complete=1,stations=3)
        r=merge.recovery([a,b,c,d])
        self.assertEqual((r['worlds'],r['return_twice'],r['orders'],r['stations']),(3,2,5,17))
        self.assertEqual(r['recovered'],['V708'])
        self.assertEqual(r['pending'],['V715'])
        self.assertEqual(r['regressed'],[])
    def test_reject_duplicate(self):
        with self.assertRaises(ValueError):merge.recovery([dict(site='V708',arm='full')]*2)
    def test_fault(self):
        a=dict(site='V718',arm='full',old_complete=2,outcome='action_timeout',complete=0,stations=1,control=0)
        r=merge.recovery([a])
        self.assertEqual(r['regressed'],['V718'])
        self.assertEqual(r['return_twice'],0)
class Discontinuity(TestCase):
    def test_cut_camera(self):
        import numpy as np
        x=np.zeros((8,20));y=x.copy()
        y[4:6,15:17]=1
        merge.received(x,y,80000000,120)
        for i,j in [(2,15),(4,2),(5,17),(4,7)]:
            with self.subTest(row=i,col=j):
                z=y.copy();z[i,j]=2
                with self.assertRaises(ValueError):merge.received(x,z,80000000,120)
        with self.assertRaises(ValueError):merge.received(x,y,80000001,120)
    def test_v708(self):
        a=merge.first_common(merge.SRC/'cut/normal/V708',merge.SRC/'full/normal/V708',900300)
        self.assertEqual(a,dict(plant=900300,requested=900300,mit=900300,observations=900260,command=900300))
