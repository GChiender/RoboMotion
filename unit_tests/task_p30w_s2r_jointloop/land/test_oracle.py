import unittest
import numpy as np
from s2r_jointloop import land_audit as audit
from s2r_jointloop.land_camera import render

class Oracle(unittest.TestCase):
    def setUp(self):
        self.scene=dict(size=[9,7],boxes=[[4.,2.,4.5,5.,1.1]])
        self.q=np.array([2.,3.5,.58,1.,0.,0.,0.])

    def test_occluded_box_and_rear(self):
        shot=audit.MjView(self.scene,0.)
        z=shot.sensor(self.q)
        self.assertEqual(z.dtype,np.uint16)
        self.assertTrue(np.array_equal(z,render(self.scene,0,self.q,noise=False)['depth_mm']))
        self.assertEqual(z[0,96],1750)
        self.assertEqual(z[1,96],1750)

    def test_inclined_world(self):
        shot=audit.MjView(self.scene,2.)
        for angle in (-.84,.33,1.14):
            self.q[3]=np.cos(angle);self.q[6]=np.sin(angle)
            self.assertTrue(np.array_equal(shot.sensor(self.q),
                          render(self.scene,0,self.q,noise=False)['depth_mm']))

    def test_zero_denominator_and_conflict(self):
        pair=[{'valid':True,'ok':True},{'valid':True,'ok':False}]
        r=audit.count(pair,'ok')
        self.assertEqual((r['correct_accept'],r['false_reject'],r['invalid']),(1,1,0))
        self.assertIsNone(r['fa_rate'])
        self.assertEqual(r['fr_rate'],.5)
        pair.append({'valid':False,'ok':True})
        r=audit.count(pair,'ok')
        self.assertEqual([r['accept'],r['false_accept'],r['reject']],[2,1,1])
        self.assertEqual(r['fa_rate'],1.)

    def test_no_partial_denominator(self):
        with self.assertRaises(ValueError):audit.count([{'valid':True,'ok':None}],'ok')
