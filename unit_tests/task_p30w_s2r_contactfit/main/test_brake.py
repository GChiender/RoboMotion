import unittest
import numpy as np
from s2r_contactfit import brake as b

class Cases(unittest.TestCase):
    def test_fade(self):
        a=np.ones((17,16,6)); u=2*a;z=b.smooth(a,u,'hip',8)
        np.testing.assert_array_equal(z[0],a[0])
        np.testing.assert_array_equal(z[8:,:4],u[8:,:4])
        np.testing.assert_array_equal(z[:,4:],a[:,4:])
        self.assertTrue(np.all(np.diff(z[:9,0,0])>0))
        self.assertEqual(z[4,0,0],1.5)
        self.assertTrue((a==1).all() and (u==2).all())
    def test_short(self):
        a=np.ones((4,16,6))
        for s in [0,1,-5,5.5]:
            with self.assertRaises(ValueError):b.smooth(a,2*a,'all',s)
        self.assertTrue(b.smooth(a,2*a,'all',8)[-1].max()<1.5)
    def test_leak(self):
        t=np.array([10,13,16,19,22])
        self.assertEqual(b.before(t,19,4),2)
        self.assertEqual(b.before(t,20,4),3)
        for q in [8,10,27]:
            with self.assertRaises(ValueError):b.before(t,q,4)
    def test_bad_time(self):
        for t in [[2,7,6,9],[2,4,4,9]]:
            with self.assertRaises(ValueError):b.before(np.array(t),7,5)
    def test_mode(self):
        t=np.arange(6)*2000000
        u=np.zeros((6,16,6));u[:,3::4,4]=np.array([5,3,5,5,3,5])[:,None]
        self.assertEqual(b.triggers(t,u),[2,5])
        for col in [1,4]:
            v=u.copy();v[2,3,col]=1.
            with self.assertRaises(ValueError):b.triggers(t,v)
        with self.assertRaises(ValueError):b.triggers(4*t,u)
