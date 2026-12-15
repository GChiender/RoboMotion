import unittest
import numpy as np
from s2r_hipphase.plant_math import shifted,MS
class Offset(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(-10,1120,2,dtype='i8')*MS
    def test_new_start(self):
        self.assertEqual([n//MS for n,_,_ in shifted(self.t,self.t,self.t,0,1000*MS)],[100,300,500,700])
    def test_same_end(self):
        self.assertEqual(shifted(self.t,self.t,self.t,0,420*MS),[(100*MS,100*MS,100*MS)])
