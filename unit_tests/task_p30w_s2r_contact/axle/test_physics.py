import numpy as np
import unittest
import mujoco as mj
from s2r_contact.selection import st,mechanics,rollout,W,I
from s2r_contact import wheel_fit as w


class Mechanism(unittest.TestCase):
    def test_intervention(self):
        z=dict(t=np.arange(30)[:,None]*2000000,v=np.ones((30,1)),link=np.zeros((30,1)),u=np.ones((29,1)),
            next=np.ones((29,1)),ns=np.full((29,1),2000000))
        p=[.5,.02,0.,0.]
        a=rollout(z,p)
        z['v'][1:,0]=-42
        np.testing.assert_array_equal(rollout(z,p),a)
        np.testing.assert_allclose(a,1.)
    def test_no_ground(self):
        m=st._load(st.SOURCE)[1]['ref_j'].model
        d=mj.MjData(m)
        joints=st.dyn.JOINTS
        i=np.array([m.joint(n).qposadr[0] for n in joints])
        j=np.array([m.joint(n).dofadr[0] for n in joints])
        rnd=np.random.default_rng(317)
        for arm in (0.,.012):
            m.dof_armature[j[W]]=arm
            for n in range(9):
                d.qpos[2]=2.
                d.qpos[i]=np.tile([0.,.72,-1.37,0.],4)+rnd.normal(0.,.065,16)
                d.qvel[:]=rnd.normal(size=m.nv)
                d.ctrl[:]=rnd.normal(size=m.nu)
                mj.mj_forward(m,d)
                self.assertEqual(d.ncon,0)
                def at(h):
                    q=d.qpos[i]+h*d.qvel[j]
                    v=d.qvel[j]+h*d.qacc[j]
                    gyro=d.qvel[3:6]+h*d.qacc[3:6]
                    return mechanics(m,q[None],v[None],gyro[None])[0]
                acc=(at(1e-6)-at(-1e-6))/2e-6
                jx=j[W]
                expected=I*acc+(I+arm)*d.qacc[jx]
                measured=d.qfrc_actuator[jx]+d.qfrc_passive[jx]
                np.testing.assert_allclose(measured,expected,rtol=0,atol=2e-9)
    def test_score_by_leg(self):
        items=np.array([[0,0,5],[0,0,6],[1,1,9]])
        delta=np.array([[[1.,1.,3.]],[[2.,2.,2.]]])
        np.testing.assert_allclose(w.error(delta,items),[np.sqrt(5),2.])
    def test_reject_wrong_fit(self):
        with self.assertRaises(ValueError):w.train({0:{},2:{}})
