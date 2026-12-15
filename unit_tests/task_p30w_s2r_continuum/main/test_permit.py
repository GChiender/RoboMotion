from s2r_continuum.permit import classify,screen_clock
import unittest
class Photos(unittest.TestCase):
    def test_early(self):self.assertEqual(classify([1],1,2),([1],[2],[3]))
    def test_complete(self):self.assertEqual(classify([1,2,3],0,3),([1,2,3],[],[]))
    def test_none(self):self.assertEqual(classify([],0,0),([],[],[1,2,3]))
    def test_failed_pose(self):self.assertEqual(classify([1,3],0,3),([1,3],[2],[]))
    def test_missing(self):
        with self.assertRaises(ValueError):classify([1],1,1)
    def test_unknown(self):
        with self.assertRaises(ValueError):classify([2],0,1)
    def test_duplicate(self):
        with self.assertRaises(ValueError):classify([1,1],0,2)
    def test_malformed(self):
        for val in [True,-1,4,2.0]:
            with self.assertRaises(ValueError):classify([],0,val)
    def test_order(self):
        with self.assertRaises(ValueError):classify([2,1],0,2)

class Clock(unittest.TestCase):
    def setUp(self):
        self.s=dict(pairs=8074,late=0,changes=0,diff_crop=0,flags=0)
    def decision(self,ms=(1000,1000),cap=5200,mins=1,**kw):
        return screen_clock(dict(self.s,**kw),ms,mins,cap)
    def test_init_exact(self):self.assertEqual(self.decision(),[])
    def test_init_outside(self):self.assertEqual(self.decision(cap=5199),['coverage'])
    def test_one_site(self):self.assertEqual(self.decision((5000,),cap=5000),[])
    def test_expired(self):self.assertIn('expired',self.decision(late=1))
    def test_budget(self):self.assertIn('budget',self.decision((57000,10),cap=70000))
    def test_bad(self):
        for x in [0,-1,True,1.1]:
            with self.assertRaises(ValueError):self.decision((x,))
    def test_changed(self):
        for k in ['diff_crop','flags','changes']:
            self.assertIn('difference',self.decision(**{k:1}))
    def test_short(self):self.assertIn('incomplete',self.decision(pairs=8073))
    def test_multiple(self):self.assertEqual(self.decision((400000,400000),cap=540000,mins=60,late=1),['expired','coverage'])
