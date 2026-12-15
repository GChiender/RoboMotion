import unittest
import numpy as np
from s2r_jointloop.phase import alter,project,part,frequency,ranking,TRAIN,sequence,BASE

class Core(unittest.TestCase):
    def test_order(self):
        a=np.arange(4*42).reshape(4,42)
        z=project(a,np.arange(16)[::-1])
        np.testing.assert_array_equal(z[0,::4],[25,21,17,13])
        np.testing.assert_array_equal(z[0,3::4],[38,34,30,26])
    def test_segments(self):
        t=np.arange(450)*20000000
        m=part(t,(int(1e9),int(8e9)))
        self.assertEqual(m.sum(),250)
        self.assertEqual(t[m][0],2e9)
    def test_frequency(self):
        t=np.arange(389)/50
        z=np.sin(2*np.pi*2.22*t[:,None]+np.arange(4))
        self.assertAlmostEqual(frequency(z),2.22,places=2)
    def test_restrictions(self):
        with self.assertRaises(ValueError):ranking({'D2':1})
        self.assertEqual(set(TRAIN),{'D1','CL2','CR1'})
        self.assertEqual(len(set(sequence())),len(sequence()))
        self.assertEqual(sequence()[0],BASE)
    def test_admissible(self):
        with self.assertRaises(ValueError):alter(None,(1.,0.,0.,0.,-.1))

class TapCheck(unittest.TestCase):
    def test_mean(self):
        from s2r_jointloop.phase import average_forces
        x=np.arange(8*4).reshape(8,4)
        t,force=average_forces(x,4500)
        np.testing.assert_array_equal(t,[2004500,4004500])
        np.testing.assert_array_equal(force,[x[:4].mean(0),x[4:].mean(0)])
        with self.assertRaises(ValueError):average_forces(x[:-1],4500)
