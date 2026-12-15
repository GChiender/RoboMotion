import unittest
import numpy as np
from s2r_corridor.yaw_motion import decompose

class TestMotion(unittest.TestCase):
    def test_split(self):
        J=np.zeros((3,22));J[:,:3]=np.eye(3);J[1,4]=.2;J[1,6]=.3
        v=np.zeros(22);v[1]=.012;v[4]=-.02;v[6]=-.03
        out=decompose(J,v,np.arange(6,22))
        np.testing.assert_allclose(out[:,1],[-.001,.004,.009,0.],atol=1e-13)
        np.testing.assert_allclose(out.sum(axis=0),v[:3],atol=1e-13)

    def test_columns(self):
        from s2r_corridor.yaw_motion import leg_projection
        J=np.zeros((3,22));J[1,6]=.5;J[1,9]=.25
        v=np.zeros(22);v[6]=.02;v[9]=-.04
        result=leg_projection(J,v,np.arange(6,22),np.array([0,1.]))
        np.testing.assert_allclose(result[:4],[-10.,0.,0.,10.])
