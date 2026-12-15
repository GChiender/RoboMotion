from s2r_coasting.blend import Blend
import numpy as np,unittest

class Handoff(unittest.TestCase):
    def test_timing(self):
        ctrl=Blend(6)
        x=np.zeros(12)
        y=x+.3
        np.testing.assert_array_equal(ctrl.update(False,True,x),x)
        for i in range(9):
            cur=y+.01*i
            out=ctrl.update(True,True,cur)
            np.testing.assert_allclose(out,cur*min(1.,(i+1)/6),rtol=0,atol=1e-12)
            np.testing.assert_allclose(cur,.3+i*.01)
    def test_no_change(self):
        for cap,size in [(False,.4),(True,.1999)]:
            ctrl=Blend(3)
            a=np.zeros(12)
            b=a+size
            np.testing.assert_array_equal(ctrl.update(True,True,b),b)
            ctrl.update(False,True,a)
            np.testing.assert_array_equal(ctrl.update(True,cap,b),b)
            np.testing.assert_array_equal(ctrl.update(True,True,b),b)
    def test_resume(self):
        ctrl=Blend(12)
        a=np.zeros(12)
        ctrl.update(False,False,a)
        ctrl.update(True,True,a+.2)
        np.testing.assert_array_equal(ctrl.update(False,True,a+.3),a+.3)
    def test_bad(self):
        with self.assertRaises(ValueError):Blend(0)
        with self.assertRaises(ValueError):Blend(3).update(True,True,np.full(12,np.nan))
