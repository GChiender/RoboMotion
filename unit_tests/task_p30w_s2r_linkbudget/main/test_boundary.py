from unittest import TestCase
from s2r_linkbudget.boundary import moved
from s2r_linkbudget.budget import MS
class Edge(TestCase):
    def setUp(self):
        self.clock={0:(6,-4*MS,0,40*MS,110*MS,1),100:(7,96*MS,100*MS,145*MS,219*MS,2),
                    200:(8,196*MS,200*MS,245*MS,315*MS,1)}
    def test_patch(self):
        altered=moved(self.clock,7,1)
        self.assertEqual(altered[100][4],240*MS+1)
        self.assertEqual(self.clock[100][4],219*MS)
        self.assertEqual(altered[200],self.clock[200])
        self.assertEqual(moved(self.clock,7,0)[100][4],240*MS)
    def test_no_overwrite(self):
        for k,d in [(6,1),(7,-1),(7,2),(9,0),(7,True)]:
            with self.assertRaises(ValueError):moved(self.clock,k,d)
