import unittest
import numpy as np
from s2r_settle import park

class TestPark(unittest.TestCase):
    def test_contact_velocity(self):
        p=[0,0,-.1]
        self.assertAlmostEqual(park.horizontal([0.,10.,0.,1.,0.,0.],p),0.)
        self.assertAlmostEqual(park.horizontal([0.,-10.,0.,1.,0.,4.],p),2.)
        self.assertAlmostEqual(park.horizontal([20.,0.,0.,0.,0.,0.],p),2.)

    def test_real_review(self):
        result=dict(status='REVIEW',index=0,permit=False,complete=False,effects=['STOP','ALERT'])
        self.assertTrue(park.held(result))
        for key,value in [('status','ACCEPTED'),('permit',True),('index',1),('effects',[])]:
            self.assertFalse(park.held(dict(result,**{key:value})))

    def test_matrix(self):
        self.assertEqual(len(park.jobs()),480)
