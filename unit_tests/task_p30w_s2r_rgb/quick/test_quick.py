import unittest
from s2r_rgb.quick import report

class Quick(unittest.TestCase):
    def test_union(self):
        x=dict(camera='video0',sequence=3,idx=1,segment=7,sha256='k')
        for a,b in [(True,False),(False,True),(True,True),(False,False)]:
            self.assertEqual(report(x,dict(x,alarm=b),dict(alarm=a)),dict(alarm=a,v10_alarm=b,combined_alarm=a or b))
    def test_mixed(self):
        x=dict(camera='video2',sequence=3,idx=1,segment=7,sha256='k')
        for k in x:
            with self.assertRaises(ValueError):report(x,dict(x,alarm=False,**{k:'bad'}),dict(alarm=False))
