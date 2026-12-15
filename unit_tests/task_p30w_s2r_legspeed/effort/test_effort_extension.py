import numpy as np
import unittest
from s2r_legspeed.effort_plant import armature
class Measurements(unittest.TestCase):
    nominal=np.repeat([.59,0.,0.,0.],4)
    def test_base(self):
        np.testing.assert_array_equal(armature('raw',self.nominal),self.nominal)
    def test_hip(self):
        np.testing.assert_array_equal(armature('hip_half',self.nominal),self.nominal*.5)
        np.testing.assert_array_equal(armature('hip_twice',self.nominal),self.nominal*2)
    def test_thigh(self):
        np.testing.assert_array_equal(armature('thigh06',self.nominal),np.repeat([.59,.06,0.,0.],4))
    def test_calf(self):
        np.testing.assert_array_equal(armature('calf06',self.nominal),np.repeat([.59,0.,.06,0.],4))
    def test_joint(self):
        for mode in ['lag5_J06','soft_J06','J06']:
            np.testing.assert_array_equal(armature(mode,self.nominal),np.repeat([.59,.06,.06,0.],4))
    def test_large(self):
        for v in (.12,.24,.59):
            np.testing.assert_array_equal(armature('J'+str(round(100*v)),self.nominal),np.repeat([.59,v,v,0.],4))
