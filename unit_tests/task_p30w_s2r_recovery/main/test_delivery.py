import unittest
from s2r_recovery.delivery import Range

class ArrivalTest(unittest.TestCase):
    def test_unreceived(self):
        a,b=Range(),Range()
        for t in range(-120,0,20):
            self.assertEqual(a.read(t,True),b.read(t,True))
        for t in (0,20,40):
            self.assertTrue(a.read(t,True))
            self.assertEqual(a.records[-1][-1],int(b.read(t,False)),t)
        self.assertTrue(a.read(60,True))
        self.assertFalse(b.read(60,True))
    def test_no_data(self):
        a=Range()
        self.assertFalse(a.read(0,True))
        self.assertFalse(a.read(20,True))
        self.assertFalse(a.read(40,True))
        self.assertTrue(a.read(60,False))
    def test_simultaneous_conflict(self):
        a=Range()
        self.assertEqual([a.read(t,t!=0) for t in range(0,160,20)],[False]*4+[True]*4)
    def test_no_unsampled_veto(self):
        a=Range()
        self.assertEqual([a.read(t,t!=60) for t in range(0,140,20)],[False]*3+[True]*4)
    def test_stale(self):
        a=Range()
        self.assertEqual([a.read(t,True,t<=40) for t in range(0,180,20)],[False]*3+[True]*5+[False])
    def test_invalid_value(self):
        a=Range()
        for t in range(0,80,20):v=a.read(t,None)
        self.assertFalse(v)
    def test_reorder(self):
        a=Range()
        a.read(0,True)
        with self.assertRaises(ValueError):a.read(0,False)

from s2r_recovery.delivery import tips
class Timing(unittest.TestCase):
    def test_first(self):
        self.assertEqual(tips(100,40,(10,20),(1,0)),[76])
    def test_equal(self):
        self.assertEqual(tips(100,40,(40,40),(1,1)),[100,100])
    def test_no_release(self):
        self.assertEqual(tips(100,40,(12,15),(2,0)),[])
    def test_invalid(self):
        for times in ((-1,0),(40,41),(4,3),(5,)):
            with self.assertRaises(ValueError):tips(100,40,times,(1,1))
