import unittest
from s2r_rgb import holdout as h
class Held(unittest.TestCase):
    def test_cover(self):
        self.assertTrue(callable(h.design))
        cases=h.design([dict(id='P'+str(i)) for i in range(37,43)])
        self.assertEqual(len(cases),24)
        self.assertEqual({k for _,_,k in cases},{'center','base'})
        self.assertEqual({m for _,m,_ in cases},{.2,1.})
        with self.assertRaises(ValueError):h.design([dict(id='P37')]*6)
