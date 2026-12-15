import unittest
import numpy as np
from s2r_pairpath import link as m
M=1_000_000
def ns(ms):
    return np.array(ms,np.int64)*M


class Jitter(unittest.TestCase):
    def example(self):
        v=ns([[0,6],[110,100],[200,209]])
        q=ns([[100,106],[210,200],[300,309]])
        h=ns([[1,16],[102,117],[235,211]])+10**13
        return v,q,h

    def test_board(self):
        self.assertEqual(m.join(*self.example())['board'].tolist(),[106*M,110*M,109*M])

    def test_minimal(self):
        self.assertEqual(m.join(*self.example())['floor'].tolist(),[9*M,15*M,24*M])

    def test_skew_stress(self):
        v,q,h=self.example()
        floor=m.join(v,q,h,10000)['floor']
        self.assertAlmostEqual(floor[0]/M,15/1.01-6,places=5)

    def test_offset(self):
        v,q,h=self.example()
        a=m.join(v+7*10**16,q+7*10**16,h-10**10)
        b=m.join(v,q,h)
        for k in ('board','floor','peer','rx_delta','switch'):
            np.testing.assert_equal(a[k],b[k])

    def test_switches(self):
        self.assertEqual(m.join(*self.example())['switch'].tolist(),[False,True,True])

    def test_lower(self):
        v,q,_=self.example()
        for x in (0,2,10,20,80):
            for y in (1,5,13,45):
                h=q+ns([x,y])+10**13
                lo=m.join(v,q,h)['floor']
                self.assertTrue(np.all((lo>=0)&(lo<=h.max(1)-10**13-q.max(1))))

    def test_invalid(self):
        v,q,h=self.example()
        with self.assertRaises(ValueError):m.join(v,v-1,h)

    def test_one(self):
        with self.assertRaises(ValueError):m.join(*(x[:,:1] for x in self.example()))


class Causal(unittest.TestCase):
    def test_recent(self):
        t=ns([0,400,900,1700,2010,2060])
        h=t+ns([1,3,4,8,8,9])+10**15
        f=ns([0,2030,2060])
        r=f+10**15+10*M
        d=m.anchor(t,h,f,r)
        self.assertEqual(d['lag'].tolist(),[9*M,7*M,7*M])
        self.assertEqual(d['count'].tolist(),[1,4,5])
        self.assertEqual(d['age'].tolist(),[0,20*M,0])

    def test_not_received(self):
        t=ns([0,10,20])
        h=ns([1,17,24])
        d=m.anchor(t,h,ns([20]),ns([19]))
        self.assertEqual(d['count'][0],2)
        self.assertEqual(d['age'][0],10*M)

    def test_not_captured(self):
        d=m.anchor(ns([0,10,20]),ns([12,16,25]),ns([8]),ns([26]))
        self.assertEqual(d['count'][0],1)
        self.assertEqual(d['lag'][0],6*M)

    def test_absent(self):
        d=m.anchor(ns([3,7]),ns([7,12]),ns([0,4000]),ns([4,4020]))
        self.assertFalse(d['valid'].any())
        self.assertTrue(np.isnan(d['lag']).all())

    def test_unordered(self):
        with self.assertRaises(ValueError):m.anchor(ns([2,1]),ns([1,2]),ns([3]),ns([7]))

    def test_boundary(self):
        d=m.anchor(ns([0]),ns([2]),ns([2000,2001]),ns([2010,2011]))
        self.assertEqual(d['valid'].tolist(),[True,False])

    def test_negative_retained(self):
        d=m.anchor(ns([0]),ns([10]),ns([9]),ns([16]))
        self.assertEqual(d['lag'][0],-3*M)

    def test_offset_independent(self):
        t,h,f,r=ns([0,10,20]),ns([1,13,24]),ns([1,19,22]),ns([9,30,37])
        a=m.anchor(t,h,f,r)
        b=m.anchor(t+10**18,h+10**11,f+10**18,r+10**11)
        for k in a:np.testing.assert_equal(a[k],b[k])

class PathFloor(unittest.TestCase):
    def test_common_stall(self):
        q=ns([[0,5],[100,105],[200,205]])
        h=ns([[20,29],[132,150],[2020,2040]])
        v=m.history(q,h)
        self.assertEqual(v.tolist(),[4*M,25*M,1815*M])

    def test_window_expiry(self):
        q=ns([[0,1],[6001,6012]])
        h=ns([[0,1],[6080,6091]])
        self.assertEqual(m.history(q,h).tolist(),[0,0])

    def test_monotone(self):
        with self.assertRaises(ValueError):m.history(ns([[0,1],[3,2]]),ns([[5,6],[4,3]]))

    def test_new_origin(self):
        a=ns([[10,11],[225,227],[301,305]])
        b=ns([[20,28],[240,250],[368,374]])
        np.testing.assert_equal(m.history(a,b,10000),m.history(a+10**17,b+10**18,10000))

    def test_board_axis_bound(self):
        q=ns([[0,5],[100,105],[200,205]])
        transfer=ns([[10,12],[12,25],[50,120]])
        h=q+transfer
        self.assertTrue(np.all(m.history(q,h,10000)<=h.max(1)-q.max(1)))
