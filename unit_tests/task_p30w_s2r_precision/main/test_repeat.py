import unittest
from s2r_precision.stationary import Repeated

class Freeze(unittest.TestCase):
    def test_five(self):
        a=Repeated()
        for t in range(0,400,100):self.assertIsNone(a.step(t,[1.,0.]))
        self.assertEqual(a.step(400,[1.,0.]),'constant_xy')
        self.assertEqual(a.step(500,[1.,1.]),'constant_xy')
    def test_gap(self):
        a=Repeated()
        for t in (0,100,200,300,500,600,700,800):self.assertIsNone(a.step(t,[1.,1.]))
        self.assertEqual(a.step(900,[1.,1.]),'constant_xy')
    def test_change(self):
        a=Repeated()
        for t in range(0,2000,100):self.assertIsNone(a.step(t,[1.+t*1e-9,2.]))
    def test_invalid(self):
        for t,xy in [(100,[float('nan'),2.]),(30,[0.]),(False,[2.,3.]),(200,None)]:
            self.assertEqual(Repeated().step(t,xy),'bad_xy')
    def test_nonmonotonic(self):
        a=Repeated()
        self.assertIsNone(a.step(10,[2.,0.]))
        self.assertEqual(a.step(10,[2.,1.]),'bad_xy')
    def test_existing_denial(self):
        from s2r_precision.stationary import veto,watch
        with veto():
            sensor=watch.Watch()
            for t in range(0,100,20):self.assertIsNone(sensor.update(t,True))
            self.assertEqual(sensor.update(100,True),'scan_missing')
            self.assertEqual(sensor.update(120,False),'scan_missing')
