import unittest
from s2r_precision.delivery import combine,link,margin,MS,TTL

class Delivery(unittest.TestCase):
    def test_first(self):
        a=[(1,2,b'1'),(2,6,b'2')]
        b=[(1,4,b'1'),(2,5,b'2'),(3,8,b'3')]
        self.assertEqual(combine(a,b),([a[0],b[1],b[2]],2,0))
    def test_conflict(self):
        with self.assertRaises(ValueError):
            combine([(1,2,b'a')],[(1,3,b'b')])
    def test_late(self):
        self.assertEqual(combine([(1,4,b'a')],[(2,2,b'b')]),([(2,2,b'b')],0,1))
    def test_age(self):
        r=([2,3,4],[2,4,7])
        self.assertEqual(link(r,4,6,1),(1,True))
        self.assertEqual(link(r,4,7,1),(2,True))
        self.assertEqual(link(r,5,6,1),(1,False))
        self.assertEqual(link(r,3,8,1),(1,True))
    def test_rx(self):
        self.assertEqual(link(([1,2],[0,20*MS]),2,20*MS,1),(1,True))
        self.assertEqual(link(([1,2],[0,20*MS+1]),2,20*MS+1,1),(1,False))
        self.assertEqual(link(([1,2],[0,1]),0,0,1),(-1,False))
    def test_budget(self):
        self.assertEqual(margin(100,100,TTL-20*MS),0)
        self.assertEqual(margin(100,100,TTL-20*MS+1),-1)

class Runs(unittest.TestCase):
    def test_after_gap(self):
        from s2r_precision.delivery import runs
        self.assertEqual(runs([True,True,True,True],[True,False,True]),[(0,1),(2,3)])
    def test_not_clear(self):
        from s2r_precision.delivery import runs
        self.assertEqual(runs([True,True,False,True,True,True],[True]*5),[(0,1),(3,5)])
    def test_all(self):
        from s2r_precision.delivery import runs
        self.assertEqual(runs([True]*3,[True]*2),[(0,2)])

class Join(unittest.TestCase):
    def test_after_arrival(self):
        from s2r_precision.delivery import wait
        self.assertEqual(wait(10,13,lambda t:t>=12),(12,True))
    def test_no_match(self):
        from s2r_precision.delivery import wait
        self.assertEqual(wait(11,12,lambda t:t>=13),(12,False))
    def test_at_bound(self):
        from s2r_precision.delivery import wait
        self.assertEqual(wait(11,12,lambda t:t==12),(12,True))
    def test_no_future(self):
        from s2r_precision.delivery import wait
        seen=[]
        self.assertEqual(wait(11,15,lambda t:seen.append(t) or t>=12),(12,True))
        self.assertEqual(seen,[11,12])
