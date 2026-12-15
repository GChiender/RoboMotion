import unittest
import numpy as np
from s2r_arrival.pulse_stress_score import residuals

class Releases(unittest.TestCase):
    def test_uneven_clipping(self):
        # A pure common target clipped on the right side no longer equals the mean.
        command=np.array([[.1,1.2,.1,1.2],[.8,.8,.8,.8]])
        common=np.full_like(command,.8)
        d,avg,extra=residuals(command,common)
        np.testing.assert_allclose(extra,[.7,0])
        np.testing.assert_allclose(d,[.55,0])
        np.testing.assert_allclose(avg,[.65,.8])
    def test_no_differential_common_is_nonzero(self):
        x=np.full((10,4),.37)
        d,avg,extra=residuals(x,x)
        np.testing.assert_allclose(d,0)
        np.testing.assert_allclose(avg,.37)
        np.testing.assert_allclose(extra,0)
    def test_hidden_residual(self):
        x=np.array([[.18,.18,-.18,-.18]])
        d,avg,extra=residuals(x,np.zeros_like(x))
        np.testing.assert_allclose(d,0)
        np.testing.assert_allclose(avg,0)
        np.testing.assert_allclose(extra,.18)
    def test_sign(self):
        x=np.array([[1,-1,1,-1],[-1,1,-1,1]])
        d,avg,extra=residuals(x,np.zeros_like(x))
        np.testing.assert_equal(d,[-1,1])
    def test_invalid(self):
        x=np.zeros((3,4))
        for cmd,ref in [(x[:1],x),(x[:,1:],x[:,1:]),(x*np.nan,x),(x,x+np.arange(4))]:
            with self.assertRaises(ValueError):residuals(cmd,ref)
    def test_last_exit(self):
        from s2r_arrival.pulse_stress_score import clear
        self.assertEqual(clear(np.array([.7,0,0,.4,0,0]),1),4)
        self.assertEqual(clear(np.array([.7,0,0,0]),1),1)
        self.assertIsNone(clear(np.array([.7,0,0,.4]),1))
    def test_bad_clocks(self):
        from s2r_arrival.pulse_stress_score import clear
        for i in [-1,3]:
            with self.assertRaises(ValueError):clear(np.zeros(3),i)
