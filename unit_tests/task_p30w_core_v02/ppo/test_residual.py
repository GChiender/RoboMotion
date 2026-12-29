"""Offline-only tests. No optimizer or checkpoint writes."""

import unittest

import numpy as np

from core_v01.world import World
from core_v02.controller import Controller
from core_v02.residual import Residual


class ResidualTests(unittest.TestCase):
    def test_action_is_bounded_and_rate_limited(self):
        base = World(controller=Controller())
        bounded = World(controller=Residual(base.joint_range, enabled=True))
        u = (0, 0.1, 0)
        bounded.controller.request(np.ones(16) * 1e6)
        delta = bounded.step(u) - base.step(u)
        expected = np.zeros((16, 6))
        expected[:4, 0] = 0.001
        expected[4:12, 0] = 0.0015
        expected[12:, 1] = 0.0375
        np.testing.assert_allclose(delta, expected, atol=1e-12)

    def test_history_tracks_command_and_accepted_target(self):
        from core_v02.residual import History

        w = World(controller=Controller())
        h = History()
        cmd = (0, 0.16, 0.36)
        first = h.observe(w, cmd).reshape(5, 53)
        self.assertEqual(first.dtype, np.float32)
        np.testing.assert_array_equal(first[:, 34:50], 0)
        np.testing.assert_allclose(first[-1, 50:], cmd)
        np.testing.assert_array_equal(first, np.tile(first[-1], (5, 1)))
        accepted = w.step(cmd)
        q0 = np.repeat([0.82, -1.6], 4)
        q0 = np.r_[[-0.05, 0.05, -0.05, 0.05], q0]
        second = h.observe(w, cmd).reshape(5, 53)
        np.testing.assert_array_equal(second[:-1], first[1:])
        np.testing.assert_allclose(second[-1, 34:46], accepted[:12, 0] - q0)
        np.testing.assert_allclose(second[-1, 46:50], accepted[12:, 1] / 20.0)
        np.testing.assert_allclose(second[-1, 0:3], w.gyro / 4.0)
        np.testing.assert_allclose(second[-1, 3:6], w.down)
        np.testing.assert_allclose(second[-1, 6:18], w.q_sample[:12] - q0)
        np.testing.assert_allclose(second[-1, 18:34], w.dq_sample / 20.0)

    def test_residual_off_and_zero_exact(self):
        base = World(controller=Controller())
        off = World(controller=Residual(base.joint_range))
        zero = World(controller=Residual(base.joint_range, enabled=True))
        for cmd in [(0, 0.16, 0)] * 25 + [(0.4, 0, -0.36)] * 25 + [(0, 0, 0)] * 30:
            expected = base.step(cmd)
            off.controller.request(np.ones(16))
            zero.controller.request(np.zeros(16))
            for w in off, zero:
                np.testing.assert_array_equal(w.step(cmd), expected)
                np.testing.assert_array_equal(w.data.qpos, base.data.qpos)
                np.testing.assert_array_equal(w.data.qvel, base.data.qvel)

    def test_posture_stop_and_missing_raw_have_no_residual(self):
        base = World(controller=Controller())
        w = World(controller=Residual(base.joint_range, enabled=True))
        for mode in ["stand"] * 30 + ["sit"] * 20 + ["stand"] * 25 + ["walk"] * 5:
            w.controller.request(np.ones(16))
            np.testing.assert_array_equal(
                w.step((0, 0, 0), mode), base.step((0, 0, 0), mode)
            )
        for i in range(10):
            w.controller.request(np.ones(16) * (-100 if i < 5 else 100))
            w.step((0.1, 0, 0))
            self.assertTrue((abs(w.controller.delta[:4]) <= 0.0040001).all())
            self.assertTrue((abs(w.controller.delta[4:12]) <= 0.0060001).all())
            self.assertTrue((abs(w.controller.delta[12:]) <= 0.1500001).all())
        w.step((0.1, 0, 0))
        np.testing.assert_array_equal(w.controller.delta, 0)
        w.controller.request(np.ones(16))
        w.reset()
        w.step((0.1, 0, 0))
        np.testing.assert_array_equal(w.controller.delta, 0)

    def test_bad_actions_and_missed_ticks(self):
        from core_v02.residual import History

        w = World()
        r = Residual(w.joint_range, enabled=True)
        for bad in np.ones(15), np.full(16, np.nan), np.full(16, np.inf):
            with self.assertRaises(ValueError):
                r.request(bad)
        h = History()
        h.observe(w, (0.2, 0, 0))
        w.step((0.2, 0, 0))
        w.step((0.2, 0, 0))
        with self.assertRaises(ValueError):
            h.observe(w, (0.2, 0, 0))

    def test_gae_and_ppo_hand_calculation(self):
        import torch
        from core_v02.residual_ppo import gae, surrogate

        reward = torch.tensor([[1.0, 2.0], [100.0, 200.0]])
        value = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        # The last step has no bootstrap; the two rows must never mix.
        adv = gae(reward, value, gamma=0.5, lam=0.5)
        torch.testing.assert_close(adv, torch.tensor([[1.75, 1.0], [150.25, 199.0]]))
        ratio = torch.tensor([2.0, 0.1, 2.0, 0.1])
        a = torch.tensor([1.0, 1.0, -1.0, -1.0])
        expected = torch.tensor([1.2, 0.1, -2.0, -0.8])
        torch.testing.assert_close(surrogate(ratio, a), expected)

    def test_no_grad_rollout_records_raw_and_targets(self):
        import torch
        from core_v02.residual_ppo import episode

        torch.manual_seed(17)
        actor = torch.nn.Linear(265, 17)
        before = {k: t.clone() for k, t in actor.state_dict().items()}
        tr = episode(actor, (0.0, -0.16, 0.0), sample=True)
        self.assertEqual(tr["observation"].shape, (150, 265))
        self.assertEqual(tr["raw"].shape, (150, 16))
        for key in "mit", "end_active":
            self.assertEqual(tr[key].shape, (150, 16, 6))
        self.assertTrue((tr["raw"].abs() > 0.15).any())
        self.assertTrue((tr["delta"][:, :4].abs() < 0.004001).all())
        self.assertTrue((tr["delta"][:, 12:].abs() < 0.150001).all())
        self.assertTrue((tr["delta"].abs() > 0).any())
        self.assertTrue(
            all(not x.requires_grad and torch.isfinite(x).all() for x in tr.values())
        )
        for k, t in actor.state_dict().items():
            torch.testing.assert_close(t, before[k], rtol=0.0, atol=0.0)
        self.assertTrue(all(p.grad is None for p in actor.parameters()))

    def test_saved_policy_probabilities_must_match(self):
        import torch
        from core_v02.residual_ppo import checked_batch, episode, policy

        net = policy()
        baseline = episode(net, (0.4, 0.0, 0.36), sample=False)
        self.assertEqual(torch.count_nonzero(baseline["delta"]).item(), 0)
        tr = episode(net, (0.0, 0.0, 0.36), sample=True)
        from core_v02.residual_ppo import _samples

        batch = checked_batch(net, [tr])
        _samples(batch)
        batch["truncated"][0, -1] = True
        with self.assertRaisesRegex(ValueError, "complete"):
            _samples(batch)
        tr["raw"].zero_()
        with self.assertRaisesRegex(ValueError, "probability"):
            checked_batch(net, [tr])

    def test_no_saturation_transfer_between_axes_or_commands(self):
        import torch
        from core_v02.residual_ppo import check_candidate

        def empty():
            return {
                "stop": torch.zeros((2, 6)),
                "saturation": torch.zeros((2, 3, 16), dtype=torch.long),
                "stop_saturation": torch.zeros((2, 16), dtype=torch.long),
            }

        ref, candidate = empty(), empty()
        ref["saturation"][0, 0, 11] = 2
        check_candidate(ref, candidate)
        candidate["saturation"][0, 1, 3] = 1
        with self.assertRaisesRegex(RuntimeError, "saturation"):
            check_candidate(ref, candidate)
        candidate = empty()
        candidate["stop_saturation"][1, 11] = 1
        with self.assertRaisesRegex(RuntimeError, "saturation"):
            check_candidate(ref, candidate)
        candidate = empty()
        candidate["stop"][0, 0] = 0.04
        with self.assertRaisesRegex(RuntimeError, "braking"):
            check_candidate(ref, candidate)

    def test_deterministic_rollout_is_never_ppo_input(self):
        from core_v02.residual_ppo import _samples, checked_batch, episode, policy

        net = policy()
        replay = episode(net, (0.0, 0.16, 0.0), sample=False)
        with self.assertRaisesRegex(ValueError, "stochastic"):
            _samples(checked_batch(net, [replay]))
