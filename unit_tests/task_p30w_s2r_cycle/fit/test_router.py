import unittest
from s2r_cycle import isolated
class Isolated(unittest.TestCase):
    def test_late_or_invalid(self):
        self.assertTrue(callable(isolated.eligible))
        self.assertFalse(isolated.eligible({'status':'OK','selected':'gpt','command':{}},False))
        self.assertFalse(isolated.eligible({'status':'HOLD','selected':None},True))
        self.assertTrue(isolated.eligible({'status':'OK','selected':'gpt','command':{'decision':'EXECUTE','steps':[{'skill':'return_home'}]}},True))
    def test_hb(self):
        self.assertTrue(callable(isolated.observe))
        a=isolated.observe([(0,0),(100,0),(200,0),(201,0),(212,212)])
        self.assertEqual(a,[True,True,True,False,False])
        self.assertEqual(isolated.observe([(0,0),(251,251)]),[True,False])
