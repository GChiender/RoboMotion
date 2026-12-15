from unittest import TestCase
from s2r_linkbudget.budget import MS, stages, capacity, delivered, expiry, WARM

class Budget(TestCase):
    def test_edge(self):
        self.assertEqual(capacity(0,100*MS,0),130*MS)
        self.assertEqual(capacity(0,100*MS+1,2),130*MS-3)
    def test_expiry(self):
        self.assertEqual(expiry(WARM),140*MS)
        self.assertEqual(expiry(10*MS),260*MS)
        self.assertEqual(expiry(10*MS-1),240*MS)
    def test_on_delivery(self):
        self.assertEqual(delivered(40*MS),40*MS)
        self.assertEqual(delivered(40*MS+1),60*MS)
        self.assertEqual(delivered(-MS),0)
    def test_negative_budget(self):
        self.assertLess(capacity(1,235*MS,10),0)
    def test_fifo(self):
        self.assertEqual(stages(30,5,9,50),(35,50,59))
        self.assertEqual(stages(80,5,9,50),(85,85,94))
    def test_invalid(self):
        for item in [(0,0,1),(2,1,2),(1,3,-1),(1,5,1.2),(1,5,True)]:
            with self.assertRaises(ValueError):capacity(*item)
        for item in [(1,-1,1,2),(1,1,0,2),(1,0,2.2,1)]:
            with self.assertRaises(ValueError):stages(*item)
    def test_worst(self):
        for margin in (0,1,41):
            for t in range(-9,11):
                bound=capacity(t,100*MS+2,margin)
                self.assertEqual(100*MS+2+bound-t+margin+20*MS,250*MS)
