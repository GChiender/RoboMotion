from unittest import TestCase
from s2r_mapshift.agent import select
class Queue(TestCase):
    maps=['P31','P07','P22']
    brakes=[dict(site=s,mode=m,stop_mm=x) for s,m,x in [('P31','drift',24),('P07','blind',55),('P22','drift',34)]]
    def test_order(self):
        self.assertEqual(select('auto','pair',self.maps,self.brakes),[('P22','drift'),('P22','blind')])
    def test_matrix(self):
        self.assertEqual(len(set(select('all','all',self.maps,self.brakes))),24)
    def test_reject(self):
        for s,m in [('P00','all'),('../P07','late'),('P07','go'),('auto','stable')]:
            with self.assertRaises(ValueError):select(s,m,self.maps,self.brakes)
    def test_empty(self):
        with self.assertRaises(ValueError):select('auto','pair',self.maps,[])
