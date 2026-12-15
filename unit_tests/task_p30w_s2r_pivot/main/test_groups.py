import unittest
import numpy as np
from s2r_pivot import groups
class Contributions(unittest.TestCase):
    def test_symmetric_pair(self):
        x=np.arange(32)
        values=5.+2*(x&1)+4*((x&6)==6)
        np.testing.assert_allclose(groups.contribution(values),[2,2,2,0,0])
