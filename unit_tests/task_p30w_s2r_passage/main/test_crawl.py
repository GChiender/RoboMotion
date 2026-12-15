from unittest import TestCase
from s2r_passage.crawl import slow

class Rate(TestCase):
    def test_cap(self):
        u=slow([1.6,4.],[1.2,4.],[.12,.16,.25])
        self.assertAlmostEqual(u[0],.036)
        self.assertAlmostEqual(u[1],.048)
        self.assertEqual(u[2],.25)
    def test_release(self):
        for q,start in [([1.6001,4],[1.2,4]),([1.2,4],[2.,4])]:
            self.assertEqual(slow(q,start,[.2,0.,0.]),[.2,0.,0.])
        for c in ([0.,0.,0.],[0.,0.,.11],[.02,.02,.2]):
            self.assertEqual(slow([1.3,4],[1.2,4],c),c)
