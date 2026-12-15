import unittest
from s2r_floorframe.turn_score import paired,screens,aggregate
class Scores(unittest.TestCase):
    def setUp(self):
        self.a=[dict(clip='CL2',seed_ns='1'),dict(clip='CL3',seed_ns='9')]
        self.b=[dict(clip='CL2',seed_ns='1'),dict(clip='CL3',seed_ns='9')]
        self.clean=dict(tilt='1')
        for k in ('hip','thigh','calf','speed','gyro'):
            for s in ('xyz' if k=='gyro' else ['FL','FR','RL','RR']):
                self.clean[k+'_'+s]=str(.15 if k=='speed' else .05 if k=='gyro' else .02)
    def test_same(self):
        self.assertTrue(paired(self.a,self.b))
    def test_missing(self):
        with self.assertRaises(ValueError):paired(self.a,self.b[:1])
    def test_duplicate(self):
        with self.assertRaises(ValueError):paired(self.a*2,self.b*2)
    def test_different(self):
        self.b[-1]['seed_ns']='8'
        with self.assertRaises(ValueError):paired(self.a,self.b)
    def test_equal(self):
        self.assertTrue(screens(self.clean))
    def test_bad(self):
        with self.assertRaises(ValueError):screens(dict(self.clean,hip_RR='nan'))
    def test_negative(self):
        with self.assertRaises(ValueError):screens(dict(self.clean,calf_RL='-.001'))
    def test_absent(self):
        with self.assertRaises(ValueError):aggregate([])
    def test_one_over(self):
        self.assertTrue(screens(self.clean))
        for k in self.clean:
            self.assertFalse(screens(dict(self.clean,**{k:float(self.clean[k])+.0001})))
