import unittest
import numpy as np
import servo_grid as sg

class TestGrid(unittest.TestCase):
    def test_extra(self):
        x=sg.Grid(10,35,5,np.array([0,10,14,30,31,35,40]))
        np.testing.assert_array_equal(x.arange(10,35,5,dtype=np.int64),[10,14,15,20,25,30,31])
        np.testing.assert_array_equal(x.arange(3),[0,1,2])
        self.assertEqual(x.called,1)
        self.assertRaises(ValueError,x.arange,10,35,5,dtype=np.int64)

    def test_activation(self):
        t=np.array([20,30])
        times=sg.arrivals(t,np.tile([4,0,0,6],4))
        np.testing.assert_array_equal(times[:,3::4],[[26]*4,[36]*4])
        np.testing.assert_array_equal(times[:,::4],[[24]*4,[34]*4])
        np.testing.assert_array_equal(times[:,1::4],[[20]*4,[30]*4])
        self.assertRaises(ValueError,sg.arrivals,t,np.array([0,2]))

    def test_short(self):
        s=sg.s
        c=s.tc.load_case(s.tc.CASES[0])
        end=c['t0']+40*s.MS
        actual=sg.simulate(c,'base',end)
        raw,_,sim,_=s.roll(c,*s.tc.plant(),'base',end)
        np.testing.assert_array_equal(actual[0]['cmd'],raw)
        np.testing.assert_array_equal(actual[0]['t'],sim['t_ns']-c['anchor'])
