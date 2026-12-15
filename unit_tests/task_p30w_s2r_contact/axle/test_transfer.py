import unittest
import numpy as np
from s2r_recheck.support import st
from s2r_contact import transfer as t


class Transfer(unittest.TestCase):
    def test_order(self):
        values=[1.,.015,.05,.45,5.5]
        bot,par=t.model(values,'sr9')
        d=st.dyn.parameter_arrays(par)[0]
        np.testing.assert_array_equal(d,np.tile([4000000,0,0,5500000],4))
        m=bot.model
        ix=np.array([m.joint(n).dofadr[0] for n in st.dyn.JOINTS])
        np.testing.assert_allclose(m.dof_armature[ix],np.tile([.59,0,0,.015],4))
        np.testing.assert_allclose(m.dof_damping[ix],np.tile([1.,1.,1.,.05],4))
    def test_negative(self):
        with self.assertRaises(ValueError):t.model([1.,.1,-.5,0.,1.],'sr9')
    def test_fraction(self):
        with self.assertRaises(ValueError):t.model([1.,.1,0.,0.,.75],'sr9')
