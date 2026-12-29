import unittest
import torch
import protocol as a


class Protocol(unittest.TestCase):
    def test_M1_closed_form_joint_sum(self):
        new = torch.tensor([[0.2, -0.2], [0.0, 0.0]])
        self.assertEqual(
            torch.as_tensor(a.gaussian_kl(torch.zeros_like(new), new)).tolist(),
            [1.0, 0.0],
        )

    def test_M2_one_sided_clip(self):
        ratio = torch.tensor([0.7, 0.7, 0.8, 1.2, 1.3, 1.3, 1.3])
        adv = torch.tensor([1, -1, -1, 1, 1, -1, 0])
        self.assertEqual(a.clip_counts(ratio, adv), (5, 2))

    def test_M3_reset_and_strict_slew(self):
        accepted = torch.tensor([[[1.0], [2.0]], [[-1.0], [-2.0]]])
        request = torch.tensor([[[1.0], [2.0]], [[-1.0], [-3.0]]])
        mask = a.slew_mask(accepted, request, 1.0)
        self.assertEqual(
            torch.as_tensor(mask).tolist(), [[[False], [False]], [[False], [True]]]
        )

    def test_M4_grid(self):
        from core_v02.residual_ppo import COMMANDS

        commands = {
            (i / 10, 0.0, s * w)
            for i in range(1, 11)
            for s in (-1, 1)
            for w in (0.18, 0.36)
        }
        plan, reserved = a.partition([*COMMANDS, *commands])
        self.assertEqual(len(plan), 4)
        self.assertTrue(all(len(row) == 6 for row in plan))
        self.assertEqual({row[4][0] for row in plan}, {0.1, 0.2, 0.3, 0.4})
        self.assertTrue(all(row[5] == (row[4][0], 0.0, -0.36) for row in plan))
        self.assertEqual(len(set(reserved)), 8)
        self.assertTrue(set(reserved).isdisjoint(x for row in plan for x in row))
        self.assertTrue(all(abs(x[2]) == 0.18 and x[0] <= 0.4 for x in reserved))
        with self.assertRaises(ValueError):
            a.partition([*COMMANDS, *(commands - {(0.2, 0.0, -0.36)})])

    def test_M5_integrity(self):
        from pathlib import Path

        with self.assertRaises(ValueError):
            a.verify(Path(__file__), "0" * 64)

    def test_M6_archived_rounds(self):
        rng = torch.get_rng_state()
        result = a.report()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(len(result.get("rounds", [])), 3)
        last = result["rounds"][-1]
        self.assertAlmostEqual(last["full_sample_kl"], 0.030675862, places=6)
        self.assertGreater(last["full_gaussian_kl"], 0.03)
        self.assertEqual(sum(len(r["per_command"]) for r in result["rounds"]), 18)
        self.assertEqual(last["matched_initial_commands"], 6)

    def test_M7_protocol_not_rollout(self):
        import numpy as np

        rng = np.random.get_state()
        result = a.report()
        np.testing.assert_equal(np.random.get_state(), rng)
        self.assertEqual([result["new_samples"], result["new_updates"]], [0, 0])
        plan = result["proposal_only"]
        self.assertEqual(plan.get("arc_speed_m_s_by_round"), [0.1, 0.3, 0.2, 0.4])
        self.assertEqual(
            plan.get("budget"), dict(rounds=4, training_samples=3600, adam_steps=72)
        )
        self.assertFalse(plan.get("approved", True))
