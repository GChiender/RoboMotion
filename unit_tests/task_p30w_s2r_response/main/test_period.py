from unittest import TestCase
import numpy as np
from s2r_response.echo import ages
class HeldAge(TestCase):
    def test_cycles(self):
        z=np.array([23,24,25,26,27,28,280,281,282,283])
        np.testing.assert_array_equal(ages(z,24),[0,1,2,3,0,0,1,2,3,0])
