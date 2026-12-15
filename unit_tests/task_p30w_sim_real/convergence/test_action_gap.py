"""Tests for action divergence and causal histories."""
import unittest
import numpy as np
import action_gap as ag


class ActionTests(unittest.TestCase):
    def test_a1_relative_clock(self):
        base=1797052024249190911
        t=base+np.array([0,100,220],np.int64)
        x=np.array([[0.,1.],[2.,3.],[8.,9.]])
        result=ag.interpolate(t,x,base+np.array([50,100,160]),base+np.array([100,220,220]))
        np.testing.assert_array_equal(result,[[1.,2.],[2.,3.],[5.,6.]])
        for q,tick in [(-1,100),(0,0),(150,150),(221,222),(160,180)]:
            self.assertRaises(ValueError,ag.interpolate,t,x,np.array([q+base]),np.array([tick+base]))

    def test_a2_pad_and_order(self):
        x=np.arange(1.,8.)[:,None]
        y=ag.sequence(x)
        np.testing.assert_array_equal(y[0,:,0],[0,0,0,0,1])
        np.testing.assert_array_equal(y[4,:,0],[1,2,3,4,5])
        np.testing.assert_array_equal(y[-1,:,0],[3,4,5,6,7])

    def test_a2_elu(self):
        x=np.array([-1.,-1e-12,0.,1e-12,1.])
        np.testing.assert_allclose(ag.elu(x),[np.exp(-1)-1,-1.e-12,0.,1.e-12,1.],atol=1e-20)

    def test_a3_groups(self):
        n=np.zeros((5,53),dtype=np.float32)
        u=np.ones_like(n)
        u[-1,50:]=0.
        v=ag.mix(n,u,1<<3)
        self.assertEqual(v[-1,28],1.)
        self.assertEqual(v.sum(),1.)
        np.testing.assert_array_equal(ag.mix(n,u,255),u)
        np.testing.assert_array_equal(ag.mix(n,u,0),n)
        self.assertEqual(ag.mix(n,u,128).sum(),4*53)
        self.assertEqual(n.sum(),0.)
        self.assertRaises(ValueError,ag.mix,n,u,256)

    def test_a3_interaction(self):
        values=np.array([[0.,0.],[1.,2.],[2.,1.],[5.,3.]])
        np.testing.assert_allclose(ag.split(values),[[2.,2.],[3.,1.]])
        self.assertRaises(ValueError,ag.split,values[:3])
