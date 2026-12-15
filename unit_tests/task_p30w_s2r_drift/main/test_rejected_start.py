import unittest,tempfile
from pathlib import Path
import numpy as np
from s2r_drift.audit import sha,verify_measures

class InsufficientWarmup(unittest.TestCase):
    def evaluate(self,bad):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            t=np.arange(-1000,60,20)
            a=np.zeros((len(t),10))
            b=np.zeros((len(t),6))
            a[:,0]=b[:,0]=t
            a[:,2]=.03
            a[:,8]=-1
            a[:,9]=t>=0
            b[:,1]=1
            if bad:a[-1,9]=0
            np.savez(root/'watch.npz',record=b)
            np.savez(root/'inertial.npz',measure=a)
            row=dict(ms=0,digest=sha(root/'inertial.npz'),gate=sha(root/'watch.npz'))
            return verify_measures(root,row,a,np.ones(len(t),bool),'持续检查')

    def test_preflight_is_not_a_slip(self):
        self.assertEqual(self.evaluate(False),0)

    def test_reject_unlatched(self):
        with self.assertRaises((RuntimeError,ValueError)):self.evaluate(True)
