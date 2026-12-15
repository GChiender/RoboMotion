from unittest import TestCase
import numpy as np
from s2r_rate.spin import Motion,MS
EPOCH=1797070548680009599

def scan(yaw,dt=5,rate=20):
    phi=np.radians(yaw)*.5
    matrix=np.zeros((len(yaw),10))
    matrix[:,8]=np.sin(phi)
    matrix[:,9]=np.cos(phi)
    matrix[:,5]=np.radians(rate)
    return Motion(EPOCH+np.arange(len(yaw),dtype='i8')*(dt*MS),matrix)

class Angles(TestCase):
    def test_seam(self):
        m=scan(179+np.arange(21)*.1)
        self.assertAlmostEqual(m.measure(EPOCH,EPOCH+100*MS)[0],2)
    def test_gap_and_exact_edges(self):
        m=scan([0,1,3],11)
        self.assertIsNone(m.measure(EPOCH,EPOCH+MS))
        self.assertAlmostEqual(scan([0,1,3],10).measure(EPOCH,EPOCH+MS)[0],.1)
    def test_start_end(self):
        m=scan([0,1,3])
        self.assertIsNone(m.measure(EPOCH-1,EPOCH+MS))
        self.assertIsNone(m.measure(EPOCH,EPOCH+10*MS+1))
    def test_still_and_sweep(self):
        m=scan([0,1,0])
        self.assertAlmostEqual(m.measure(EPOCH,EPOCH+10*MS)[0],0)
        self.assertAlmostEqual(m.measure(EPOCH,EPOCH+10*MS)[2],2)
    def test_interpolate(self):
        m=scan([0,.1,.2])
        self.assertAlmostEqual(m.measure(EPOCH+1,EPOCH+10*MS-1)[0],.2-4e-8,places=10)
    def test_sense(self):
        m=scan([1,0,-1],rate=-200)
        self.assertAlmostEqual(m.measure(EPOCH,EPOCH+10*MS)[0],-2)
    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            scan([0,1]).measure(EPOCH+1,EPOCH)
    def test_integral_partial(self):
        m=scan([0,.1,.2],rate=[0,40,80])
        self.assertAlmostEqual(m.measure(EPOCH+MS,EPOCH+9*MS)[1],.32)
    def test_roll(self):
        m=np.zeros((2,10))
        m[:,6]=.5
        m[:,9]=np.sqrt(.75)
        m[:,4]=np.radians(20)
        r=Motion(EPOCH+np.array([0,10*MS]),m)
        self.assertAlmostEqual(r.measure(EPOCH,EPOCH+10*MS)[1],.2*np.sin(np.pi/3))
    def test_bad_quaternion(self):
        with self.assertRaises(ValueError):
            Motion(np.array([0,1]),np.zeros((2,10)))
    def test_repeated(self):
        with self.assertRaises(ValueError):
            scan([0,0],dt=0)

from s2r_rate.spin import cap_degrees,latest
class Limits(TestCase):
    def test_rate(self):
        self.assertAlmostEqual(cap_degrees(.18,200*MS),np.degrees(.036))
    def test_bad_range(self):
        for rate,age in [(-1,MS),(1,-1),(np.nan,MS),(.1,1.)]:
            with self.assertRaises(ValueError):
                cap_degrees(rate,age)
    def test_prior(self):
        ts=np.array([10,16,28])
        self.assertEqual([latest(ts,i,5) for i in [9,10,15,16,20,22,28,33,34]],
                         [None,0,0,1,1,None,2,2,None])

from s2r_rate.spin import seen_at
from s2r_rate.spin_run import gap, label, host_to_board
class Coverage(TestCase):
    def test_frontier(self):
        pairs=[(np.array([70,82,99]),np.array([110,120,130])),
               (np.array([73,86,101]),np.array([115,121,131]))]
        self.assertEqual(seen_at(pairs,120),82)
        self.assertEqual(seen_at(pairs,122),86)
        self.assertIsNone(seen_at(pairs,95))
    def test_local_delay(self):
        h=np.array([100,110,120])*MS
        b=EPOCH+np.array([0,5,10])*MS
        self.assertEqual(host_to_board(105*MS,h,b),EPOCH+2500000)
        self.assertIsNone(host_to_board(121*MS,h,b))
        self.assertIsNone(host_to_board(105*MS,h*2,b))
    def test_boundary(self):
        self.assertEqual(label(6,[(5,6),(6,9)]),'D8')
        self.assertEqual(label(9,[(5,6),(6,9)]),'rest')
    def test_missing(self):
        ts=np.array([10,12,15,19])
        self.assertTrue(gap(ts,10,16,3))
        self.assertFalse(gap(ts,10,15,3))
        self.assertTrue(gap(ts,11,20,4))

from s2r_rate.spin import forecast
class Predict(TestCase):
    def test_not_future(self):
        sensor=scan([0,.1,.2,10],rate=[20,20,20,500])
        clock=np.arange(4)*5*MS
        when,estimate,sweep=forecast(sensor,clock,EPOCH,10*MS,20*MS)
        self.assertEqual(when,EPOCH+10*MS)
        self.assertAlmostEqual(estimate,.6)
        self.assertAlmostEqual(sweep,.2)
    def test_stale(self):
        sensor=scan([0,.1,.2,.3])
        clock=np.arange(4)*5*MS
        self.assertIsNone(forecast(sensor,clock,EPOCH,35*MS+1,0))
        self.assertIsNone(forecast(sensor,clock,EPOCH,0,0))
        self.assertIsNone(forecast(sensor,clock,EPOCH,-1,0))
    def test_break(self):
        sensor=scan([0,.1,.2,.3])
        clock=np.array([0,25,30,35])*MS
        self.assertIsNone(forecast(sensor,clock,EPOCH,35*MS,0))
