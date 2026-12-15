import unittest
import numpy as np
from support_gap import corrections, onset, deceleration, stationary

MS=1_000_000


class Geometry(unittest.TestCase):
    def test_oblique_cylinder_support(self):
        x=np.tile([.003,-.004,.002,-.001],(6,1))
        projection=np.tile([.5,.8,1.,.25],(6,1))
        x[0,0]=.01
        np.testing.assert_allclose(corrections(x,projection),[.006,-.005,.002,-.004])

    def test_no_radius_for_vertical_cylinder(self):
        for v in (0.,np.nan,1.01):
            with self.assertRaises(ValueError):
                corrections(np.ones((4,4))*.002,np.full((4,4),v))

    def test_static_no_hidden_motion_or_gaps(self):
        x=np.arange(790,1220,2,dtype=np.int64)*MS
        v=np.zeros((len(x),12))
        v[x<800*MS]=.8
        self.assertEqual(stationary(x,v).sum(),200)
        for t in (x[:80],np.delete(x,[24,25,26])):
            with self.assertRaises(ValueError):
                stationary(t,v[:len(t)])
        v[32,4]=.1
        with self.assertRaises(ValueError):
            stationary(x,v)


class Response(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-34,362,2,dtype=np.int64)*MS
        self.v=np.zeros_like(self.t,dtype=float)

    def test_direction_and_transients(self):
        self.v[(self.t>=0)&(self.t<10*MS)]=1.
        self.v[(self.t>=10*MS)&(self.t<14*MS)]=-.04
        self.v[self.t>=64*MS]=-.04
        self.assertEqual(onset(self.t,self.v,.02,-1),64*MS)
        self.assertIsNone(onset(self.t,self.v,.05,-1))

    def test_reference_is_pre_release_median(self):
        self.v[:]=2.
        self.v[self.t>=98*MS]-=.002
        self.assertEqual(onset(self.t,self.v,.0015,-1),98*MS)

    def test_ignore_confirmation_after_end(self):
        self.v[self.t>=296*MS]=-.1
        self.assertIsNone(onset(self.t,self.v,.02,-1))

    def test_braking_requires_prior_excitation_and_full_confirmation(self):
        self.assertIsNone(deceleration(self.t,self.v,-1,300))
        self.v[(self.t>=195*MS)&(self.t<296*MS)]=-1.2
        self.assertIsNone(deceleration(self.t,self.v,-1,300))
        self.assertEqual(deceleration(self.t,self.v,-1,360),296*MS)
        self.assertIsNone(deceleration(self.t,self.v,1,360))

    def test_no_missing_samples_or_partial_pre_history(self):
        for mask in (self.t>=-8*MS, (self.t<60*MS)|(self.t>80*MS)):
            with self.assertRaises(ValueError):
                onset(self.t[mask],self.v[mask],.02,-1)

    def test_preexisting_brake_is_not_a_crossing_at_220ms(self):
        self.v[(self.t>=190*MS)&(self.t<216*MS)]=-1.5
        self.assertIsNone(deceleration(self.t,self.v,-1,300))
        self.v[(self.t>=216*MS)&(self.t<220*MS)]=-1.
        self.assertEqual(deceleration(self.t,self.v,-1,300),220*MS)
