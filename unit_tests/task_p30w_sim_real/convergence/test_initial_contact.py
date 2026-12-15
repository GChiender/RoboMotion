import unittest
import numpy as np
import initial_contact as ic


class InitialContact(unittest.TestCase):
    def test_ic1_oriented_lower_edge(self):
        size=np.tile([.1,.02],(4,1))
        axis=np.array([[1.,0,0],[0,0,1],[0,.8,-.6],[0,-.8,.6]])
        expected=[0,.08,.008,.008]
        np.testing.assert_allclose(ic.clearance(np.full(4,.1),axis,size),expected,atol=1.e-15)

    def test_ic2_weighted_boundaries(self):
        t=np.array([0,10,12,30,50,68],dtype=np.int64)*1000000
        load=np.array([1.,4.,.8,2.,.8])
        self.assertEqual(ic.first(t,load>1.,20),30.)
        self.assertIsNone(ic.first(t,load>1.,21))
        self.assertAlmostEqual(ic.average(t,load,11000000,32000000),(4+.8*18+2*2)/21)
        self.assertRaises(ValueError,ic.average,t,load,11000000,69000000)

    def test_ic3_sustained(self):
        t=np.arange(16,dtype=np.int64)*10000000
        loads=np.ones((15,4))*100.
        loads[1,2]=1.
        v=np.zeros(15)
        v[2]=-.011
        v[3]=.01
        self.assertEqual(ic.settled(t,loads,v),30.)
        v[-1]=-.12
        v[4]=.12
        self.assertIsNone(ic.settled(t,loads,v))

    def test_ic4_short_existing(self):
        name=ic.tc.CASES[2]
        c=ic.tc.load_case(name)
        z=ic.replay(c,*ic.tc.plant(),'base500',20*ic.MS)
        self.assertGreater(len(z['t']),30)
        np.testing.assert_allclose(z['gap_mm'][0],[8.58685,13.84775,0.,13.7844],atol=.00001)
        self.assertAlmostEqual(z['load_N'][0,2],104.93005548,places=6)
        self.assertEqual(z['t'][-1],20*ic.MS)
        np.testing.assert_allclose(z['load_N'].sum(1),z['constraint_N'],atol=1.e-8)

    def test_ic5_first_mismatch(self):
        t=np.array([0,5,10,15,20],np.int64)
        u=np.zeros((5,4))
        v=u.copy()
        v[2,3]=1.e-12
        self.assertEqual(ic.first_diff(t,u,v),10)
        self.assertIsNone(ic.first_diff(t,u,u))
        self.assertRaises(ValueError,ic.first_diff,t,u,v[:4])

    def test_ic6_assertions(self):
        c=ic.tc.load_case(ic.tc.CASES[2])
        z=ic.replay(c,*ic.tc.plant(),'base500',20*ic.MS)
        z['load_N'][0,2]+=.1
        self.assertRaises(AssertionError,ic.verify,c,'base500',z)
