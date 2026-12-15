import unittest,math
from s2r_corridor.yaw import taper

class TestTaper(unittest.TestCase):
    def test_mid(self):
        u=[.15,.01,-.12]
        a=taper(u,.062,True)
        self.assertAlmostEqual(a[0],.1225)
        self.assertEqual(a[1:],u[1:])
        self.assertEqual(u[0],.15)
    def test_stop(self):
        self.assertEqual(taper([.12,.01,-.12],.052,False),[0.,0.,0.])
        self.assertEqual(taper([0.,0.,0.],.04,True),[0.,0.,0.])
    def test_edges(self):
        for x in [.1,.10001,.024,-.01]:
            self.assertEqual(taper([.15,0.,.1],x,True),[.15,0.,.1])
        self.assertAlmostEqual(taper([.15,0.,.1],.02400001,True)[0],.095)
        self.assertEqual(taper([.08,0.,.03],.05,True),[.08,0.,.03])
    def test_nan(self):
        with self.assertRaises(ValueError):taper([.15,0.,.1],math.nan,True)
