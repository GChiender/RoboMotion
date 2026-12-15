import unittest
import numpy as np
from s2r_provenance.drive import estimate


class TestDrive(unittest.TestCase):
    def test_consensus(self):
        for v in (-.1, .1):
            self.assertAlmostEqual(estimate([v]*4, [0]*4, 'robust'), v)
            self.assertAlmostEqual(estimate([v]*4, [0]*4, 'shrink'), v/2)
            self.assertAlmostEqual(estimate([v]*4, [0]*4, 'reverse'), -v/2)

    def test_outlier(self):
        self.assertAlmostEqual(estimate([.1]*3+[-2], [0]*4, 'mean'), -.2)
        self.assertAlmostEqual(estimate([.1]*3+[-2], [0]*4, 'robust'), .1-.04/3, places=5)

    def test_lifted(self):
        self.assertAlmostEqual(estimate([.1]*3+[-2], [0]*3+[.16], 'gap'), .1, places=6)

    def test_invalid(self):
        for x in ([0]*3, [0,0,np.nan,0]):
            with self.assertRaises(ValueError):
                estimate(x, [0]*4, 'mean')

class TestContactProjection(unittest.TestCase):
    def test_projection_yaw_axle_and_translation(self):
        import mujoco as mj
        from s2r_provenance.drive import constraints
        axles = ''.join(f'<body pos="{x} {y} 0"><joint axis="0 1 0"/>'
                        f'<geom type="cylinder" size=".1 .02" zaxis="0 {sign} 0"/></body>'
                        for x in (.2, -.2) for y, sign in ((.2, 1), (-.2, -1)))
        model = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".01"/>'+axles+
            '</body></worldbody></mujoco>')
        data = mj.MjData(model)
        data.qpos[2] = .103
        data.qpos[3:7] = np.array([1, 0, 0, 1])/np.sqrt(2)
        data.qvel[:2] = [-.1, .7]
        data.qvel[-4:] = [1, -1, 2, -2]
        mj.mj_forward(model, data)
        direction, speeds, gap = constraints(model, data, {j+1:j for j in range(4)})
        np.testing.assert_allclose(direction, [0,1], atol=1e-12)
        np.testing.assert_allclose(speeds, [.1,-.1,.2,-.2], atol=1e-12)
        np.testing.assert_allclose(gap, .003, atol=1e-12)
