import unittest
from s2r_obstruction.motion_review import reasons

class Screen(unittest.TestCase):
    base = dict(abs_deg=1.,max_deg=1.42384,force=10.,dv=.1)
    good = dict(abs_deg=.98,max_deg=1.42384,force=9.,dv=.09,ratio=1.10,peak=14.)

    def test_group_gate(self):
        self.assertEqual(reasons(self.base,self.good),[])
        for key,value in dict(abs_deg=1.,max_deg=1.43794,force=10.,dv=.1,ratio=1.101,peak=15.).items():
            self.assertEqual(reasons(self.base,dict(self.good,**{key:value})),[key])

    def test_invalid(self):
        for key in self.good:
            with self.assertRaises(ValueError):reasons(self.base,dict(self.good,**{key:float('nan')}))
