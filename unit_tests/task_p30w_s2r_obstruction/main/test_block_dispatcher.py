from unittest import TestCase
from s2r_obstruction.agent import select,load,read,HERE
class Select(TestCase):
    @classmethod
    def setUp(cls):
        cls.maps=load();cls.rows=read(HERE/'评估/工单.csv')
    def test_auto(self):
        self.assertEqual(select('auto','detour',self.maps,self.rows),[('P72','detour')])
    def test_all(self):
        self.assertEqual(len(select('all','all',self.maps,self.rows)),180)
    def test_unknown(self):
        for site,mode in [('other','normal'),('../X','detour'),('Z402','bad'),('auto','normal')]:
            with self.assertRaises(ValueError):select(site,mode,self.maps,self.rows)
    def test_empty(self):
        with self.assertRaises(ValueError):select('auto','detour',self.maps,[])
    def test_closed(self):
        self.assertEqual(select('W132','occluded',self.maps,self.rows),[('W132','occluded')])
