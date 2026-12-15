import unittest
import numpy as np
from s2r_endtour.motion import MS,window

class History(unittest.TestCase):
    def setUp(self):
        self.i=MS*np.arange(14,46,5)
        self.j=MS*np.arange(1,46,2)
        self.m=self.j.copy()
        self.d=np.repeat([4*MS,0],[4,12])
        self.t=34*MS

    def test_board_history(self):
        a,b,c=window(self.i,self.j,self.m,self.t,self.d)
        self.assertEqual(self.i[a].tolist(),(MS*np.array([14,19,24,29,34])).tolist())
        self.assertEqual(self.j[b[-1]],33*MS)
        self.assertEqual(self.m[c[-1,0]],29*MS)
        self.assertEqual(self.m[c[-1,12]],33*MS)
        self.assertEqual(c.shape,(5,16))

    def test_future_endpoint(self):
        with self.assertRaises(ValueError):window(self.i,self.j,self.m,self.t-1,self.d)

    def test_stale(self):
        for args in [
              (self.i,self.j[12:],self.m,self.t,self.d),
              (self.i,np.delete(self.j,[12,13]),self.m,self.t,self.d),
              (self.i,self.j,np.delete(self.m,[12,13]),self.t,self.d),
              (self.i,self.j,self.m,self.t,self.d[:-1]),
              (self.i,self.j,self.m,self.t,-self.d),
              (self.i[::-1],self.j,self.m,self.t,self.d),
              (self.i,self.j,self.m,self.t-10*MS,self.d),
              (self.i,self.j,self.m,self.t,-self.d.astype(float))]:
            with self.subTest(): 
                with self.assertRaises(ValueError):window(*args)

    def test_exact_limits(self):
        i=MS*np.arange(20,61,10);j=MS*np.arange(4,61,4)
        self.assertEqual(window(i,j,j,60*MS,self.d)[0][-1],4)
        i[1]-=1
        with self.assertRaises(ValueError):window(i,j,j,60*MS,self.d)
