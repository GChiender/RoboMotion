import unittest
import mujoco as mj
import numpy as np
from s2r_crossing import tread


def sample():
    m=mj.MjModel.from_xml_string('''<mujoco>
      <option timestep=".0005" cone="elliptic" tolerance="1e-12"/>
      <worldbody>
        <geom type="plane" size="3 3 .1" friction=".7 .1 .1"/>
        <body pos="0 0 .099">
          <freejoint/>
          <body><joint axis="0 1 0"/><geom type="sphere" size=".1" mass="1" friction=".7 .1 .1"/></body>
          <geom type="sphere" size=".01" mass=".1" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>''')
    return m,mj.MjData(m)


class Tread(unittest.TestCase):
    def test_rolling_tangent_on_plane(self):
        m,d=sample()
        tread.step(m,d,{2:1},(.7,.3))
        self.assertEqual(d.ncon,1)
        c=d.contact[0]
        self.assertEqual(c.frame.tolist(),[0.,0.,1.,1.,0.,0.,0.,1.,0.])
        self.assertEqual(c.friction[:2].tolist(),[.7,.3])

    def test_crosswise_and_yaw(self):
        for i,pair in enumerate(((.7,.3),(.3,.7))):
            for j in range(2):
                for rotated in (0,1):
                    m,d=sample()
                    if rotated:d.qpos[3:7]=np.array([1.,0.,0.,1.])/np.sqrt(2)
                    d.qvel[j]=4.
                    self.assertEqual(tread.step(m,d,{2:1},pair),1)
                    w=np.zeros(6)
                    mj.mj_contactForce(m,d,0,w)
                    self.assertGreater(w[0],0.)
                    # Independent world-frame observation at the saturated edge of the cone.
                    force=d.contact[0].frame.reshape(3,3).T@w[:3]
                    self.assertAlmostEqual(-force[j]/force[2],pair[j^rotated],places=10)
                    self.assertLess(d.qvel[j],4.)
                    self.assertAlmostEqual(force[1-j],0.,places=10)

    def test_non_wheel_contact_unchanged(self):
        m,d=sample()
        d.qvel[:2]=[3.,1.]
        old=mj.MjData(m)
        old.qvel[:]=d.qvel
        for _ in range(8):
            mj.mj_step(m,old)
            self.assertEqual(tread.step(m,d,{},(.7,.3)),0)
            np.testing.assert_array_equal(d.qvel,old.qvel)
            np.testing.assert_array_equal(d.qpos,old.qpos)

    def test_isotropic_rotation_preserves_force(self):
        m,d=sample()
        d.qvel[:2]=[3.,1.]
        old=mj.MjData(m)
        old.qvel[:]=d.qvel
        mj.mj_step(m,old)
        tread.step(m,d,{2:1},(.7,.7))
        np.testing.assert_allclose(d.qvel,old.qvel,atol=1e-12,rtol=1e-12)

    def test_axis_normal_to_plane_is_invalid(self):
        m,d=sample()
        d.qpos[3:7]=np.array([1.,1.,0.,0.])/np.sqrt(2)
        with self.assertRaisesRegex(ValueError,'rolling direction'):
            tread.step(m,d,{2:1},(.7,.3))

    def test_invalid_pair(self):
        for pair in ((0.,.7),(.7,1.01),(float('nan'),.3)):
            m,d=sample()
            with self.assertRaisesRegex(ValueError,'coefficient'):
                tread.step(m,d,{2:1},pair)

class Selection(unittest.TestCase):
    def setUp(self):
        from s2r_crossing import tread_run as run
        self.runbook=run
        self.rows=[dict(series=k,lead=0,trial=i,**dict.fromkeys(run.contact.METRICS,1.))
                   for i in range(len(run.GRID)) for k in run.DEV]

    def test_lock_controls_and_select_anisotropic(self):
        i,rank=self.runbook.choose(self.rows)
        self.assertEqual(i,2)
        self.assertEqual(rank[0]['best_overall'],1)
        self.rows[-1]['yaw']=.5
        self.assertEqual(self.runbook.choose(self.rows)[0],9)

    def test_no_d_in_c(self):
        self.rows[-1]['series']='D12'
        with self.assertRaisesRegex(ValueError,'development'):
            self.runbook.choose(self.rows)
        with self.assertRaisesRegex(ValueError,'split'):
            self.runbook.choose(self.rows[:-1])

    def test_nan_refused(self):
        self.rows[-1]['gyro']=np.nan
        with self.assertRaises(ValueError):self.runbook.choose(self.rows)
