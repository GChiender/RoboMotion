from unittest import TestCase
import numpy as np
from s2r_response.sensor import smooth
class Speed(TestCase):
    def test_filter(self):
        y=np.array([0.,1.,-3.])
        x=np.array([2.,3.,1.])
        a=np.array([0.,1.,3.])
        result=smooth(y,x,a)
        np.testing.assert_array_equal(result,[2.,2.,-2.])
        np.testing.assert_array_equal(result+a*(result-y),x)
        np.testing.assert_array_equal(y,[0.,1.,-3.])
