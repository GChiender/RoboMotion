from unittest import TestCase
from math import radians
from s2r_mapshift.residual import perturb,load,cases
class Replay(TestCase):
    row=dict(duration=1000,error=-2.)
    def test_before_after(self):
        for t in (-1,0,1800):self.assertEqual(perturb(self.row,'jitter',t),(0.,0.))
    def test_profile(self):
        self.assertEqual(perturb(self.row,'jitter',500),(0.,radians(-1)))
        self.assertEqual(perturb(self.row,'jitter',1600),(0.,radians(-2)))
    def test_matrix(self):
        a=cases(list(load()))
        self.assertEqual(len(a),102)
        self.assertEqual(len({x['site'] for x in a}),30)
        for i in range(0,len(a),3):
            x,y,z=a[i:i+3]
            self.assertEqual(x['first'],z['first'])
            self.assertAlmostEqual(.5*(x['error']+y['error']),z['error'])
    def test_wrong_mode(self):
        with self.assertRaises(ValueError):perturb(self.row,'stable',500)
