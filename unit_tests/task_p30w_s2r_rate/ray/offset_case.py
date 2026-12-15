from unittest import TestCase
from s2r_rate.ray_offset import move
import numpy as np

class Lever(TestCase):
    def test_near(self):
        m=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        np.testing.assert_allclose(move(np.array([1.,0.,0.]),m,np.eye(3),np.array([[1,0,0]]),2),[[-.5,-1.5,0]])
    def test_still(self):
        i=np.eye(3)
        np.testing.assert_allclose(move(np.ones(3),i,i,i,1.),i)
