import unittest
from s2r_contact import sustain as s

class Ranking(unittest.TestCase):
    def test_fair(self):
        def row(n,t,e=1.):return dict(name=n,tip_s=t,gyro=e,worst_leg=e,speed=e,yaw=e,tilt=e)
        a=[row('D1',None),row('D1R',1.5)]
        b=[row('D1',2.),row('D1R',2.)]
        self.assertLess(s.rank(b),s.rank(a))
        c=[row('D1',2.,.9),row('D1R',2.)]
        self.assertLess(s.rank(c),s.rank(b))
    def test_future(self):
        with self.assertRaises(ValueError):s.rank([dict(name='D1'),dict(name='D2R')])
