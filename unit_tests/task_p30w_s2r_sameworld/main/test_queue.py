import unittest
from s2r_sameworld.queue import decide,choose
class Order(unittest.TestCase):
    def setUp(self):
        self.x=dict(site='V702',arm='normal',control='0',complete='2',stations='6',end_ms='836000',reason='complete',fault_ms='',trace='7'*64)
    def test_priority(self):
        self.assertEqual(choose([self.x,dict(self.x,end_ms='807000',site='V710')],10)['site'],'V710')
        self.assertEqual(choose([self.x],60)['site'],'V702')
    def test_no_order(self):
        for k,v in dict(site='../V701',arm='copy',control='1',complete='1',stations='5',end_ms='910000',fault_ms='406000',reason='review',trace='').items():
            self.assertIsNone(choose([dict(self.x,**{k:v})],30))
    def test_controls(self):
        for site in ['V701','V707','V719','V721']:
            self.assertFalse(decide(dict(self.x,site=site),0))
    def test_limit(self):
        self.assertTrue(decide(self.x,64));self.assertFalse(decide(self.x,65))
        for x in [-1,False,901,1.5]:
            with self.assertRaises(ValueError):decide(self.x,x)
