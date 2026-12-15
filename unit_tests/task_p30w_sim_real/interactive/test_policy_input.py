"""P30W offline default policy. Never create a simulator or touch devices."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from policy_input import Actor, DEFAULT, ort

Q0 = np.array([-.05,.05,-.05,.05] + [.82]*4 + [-1.6]*4 + [0.]*4)
NAMES = tuple(f"{leg}_{part}_joint" for part in ("hip","thigh","calf","foot")
              for leg in ("FL","FR","RL","RR"))
ARGS = (np.array([.4,-.8,1.2]), [0.,0.,-1.], Q0 + np.arange(16)/100,
        np.arange(16)/10, [.25, -.1, .3])


def expected_frame(command, action):
    return np.array([.1,-.2,.3,0,0,-1,*np.arange(12)/100,*np.arange(16)/200,
                     *(action*.25),*command], dtype=np.float32)


class PolicyTests(unittest.TestCase):
    def test_fixed_schema(self):
        a = Actor()
        self.assertEqual(tuple(a.names), NAMES)
        self.assertEqual(a.dt, .02)
        np.testing.assert_array_equal(a.q0, Q0)

    def test_wrong_hash(self):
        with patch.object(Path, "read_bytes", return_value=b"wrong"), self.assertRaisesRegex(ValueError, "SHA"):
            Actor()

    def test_observations_history_and_action(self):
        a = Actor()
        action = np.arange(16, dtype=np.float32) - 5
        a._session = Mock()
        a._session.run.return_value = [action[None, :]]
        past = np.zeros(16)
        history = []
        for i in range(7):
            cmd = [.25, -.1, .3+i/100]
            a.step(*ARGS[:4],cmd)
            self.assertTrue(a._session.run.called)
            names, feeds = a._session.run.call_args.args
            self.assertEqual(names, ["actions"])
            frame = expected_frame(cmd, past)
            history = (history + [frame])[-5:] if history else [frame]*5
            self.assertEqual(feeds["actor_obs"].dtype, np.float32)
            np.testing.assert_allclose(feeds["actor_obs"], frame[None,:], atol=1e-7)
            np.testing.assert_allclose(feeds["vae_obs"], np.hstack(history)[None,:], atol=1e-7)
            past = action

    def test_output_columns_and_clipping(self):
        a = Actor()
        action = np.linspace(-120,120,16, dtype=np.float32)
        a._session = Mock()
        a._session.run.return_value = [action[None,:]]
        out = a.step(*ARGS)
        self.assertEqual(out.shape,(16,6))
        clipped = np.clip(action,-100,100).astype(float)
        np.testing.assert_allclose(out[:,0],Q0+np.r_[clipped[:12]*.25,[0.]*4])
        np.testing.assert_allclose(out[:,1],np.r_[[0.]*12,clipped[12:]*5])
        np.testing.assert_array_equal(out[:,2],0)
        np.testing.assert_array_equal(out[:12,3:], np.tile([80,9,110],(12,1)))
        np.testing.assert_array_equal(out[12:,3:], np.tile([0,3,60],(4,1)))
        a.step([800.,-600.,0], *ARGS[1:])
        frame = a._session.run.call_args.args[1]["actor_obs"][0]
        np.testing.assert_array_equal(frame[:3],[100,-100,0])
        np.testing.assert_array_equal(frame[34:50], clipped*.25)

    def test_bad_input_and_bad_model_do_not_advance(self):
        a = Actor()
        a._session = Mock()
        for i, bad in [(0, [0.,0.]), (1,[0.,0.,-9.81]), (2,np.zeros(12)),
                       (3,np.full(16,np.nan)), (4,[0.,0.,np.inf])]:
            args = list(ARGS)
            args[i] = bad
            with self.assertRaises(ValueError):
                a.step(*args)
        self.assertFalse(a._session.run.called)
        for bad in [np.zeros((1,12)), np.full((1,16),np.nan)]:
            a._session.run.return_value = [bad]
            with self.assertRaises(ValueError):
                a.step(*ARGS)
        a._session.run.return_value = [np.ones((1,16))]
        a.step(*ARGS[:4],[0.,0.,0.])
        history = a._session.run.call_args.args[1]["vae_obs"].reshape(5,53)
        np.testing.assert_array_equal(history, np.tile(history[-1],(5,1)))
        np.testing.assert_array_equal(history[:,34:50],0.)

    def test_real_model_against_independent_onnx_and_reset(self):
        a = Actor()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        ref = ort.InferenceSession(str(DEFAULT/"policy.onnx"), opts, providers=["CPUExecutionProvider"])
        frame = expected_frame(ARGS[-1], np.zeros(16))
        history = np.tile(frame,(1,5))
        expected = ref.run(["actions"], {"actor_obs":frame[None,:], "vae_obs":history})[0][0]
        self.assertGreater(float(np.linalg.norm(expected)), .01)
        out = a.step(*ARGS)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out[:12,0], Q0[:12]+.25*expected[:12], atol=1e-6)
        np.testing.assert_allclose(out[12:,1], 5*expected[12:], atol=1e-5)
        self.assertFalse(np.allclose(out, a.step(*ARGS)))
        a.reset()
        np.testing.assert_array_equal(out, a.step(*ARGS))
