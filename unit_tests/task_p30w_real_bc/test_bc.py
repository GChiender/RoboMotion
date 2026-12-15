import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from real_bc import train as bc

DATA = (
    Path(__file__).resolve().parent.parent
    / "task_p30w_rl_data/observations/samples.npz"
)


class Behavior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(DATA, allow_pickle=False) as z:
            cls.d = dict(z)

    def test_T1_partition(self):
        a, b = bc.partition(self.d)
        self.assertEqual((len(a), len(b)), (1021, 999))
        self.assertEqual(set(self.d["clip_id"][a]), {4, 5})
        self.assertEqual(set(self.d["clip_id"][b]), {6, 7})
        self.assertLess(
            self.d["target_board_ns"][a].max(), self.d["history_imu_ns"][b].min()
        )

    def test_T2_reject(self):
        for key, value in [
            ("actor_obs", np.nan),
            ("history_state_ns", 2**62),
            ("clip_id", 6),
            ("target_board_ns", 0),
            ("history_target_ns", 0),
            ("axis_names", "wheel"),
        ]:
            with self.subTest(key=key):
                x = self.d[key].copy()
                x.flat[0] = value
                with self.assertRaises(ValueError):
                    bc.partition(dict(self.d, **{key: x}))

    def test_T3_actor(self):
        actor = bc.Actor()
        x = torch.tensor(self.d["actor_obs"][:8])
        h = torch.tensor(self.d["vae_obs"][:8])
        self.assertEqual(actor(x, h).shape, (8, 16))
        torch.testing.assert_close(actor(x, h), x[:, 34:50] * 4)
        with self.assertRaises(ValueError):
            actor(x, h[:, :264])

    def test_T4_units(self):
        measured = self.d["mit_measured"]
        np.testing.assert_allclose(
            bc.physical(self.d["action_proxy"]),
            np.c_[measured[:, :12, 0], measured[:, 12:, 1]],
            atol=1e-6,
        )

    def test_T5_sections(self):
        _, ids = bc.partition(self.d)
        m = bc.groups(self.d, ids)
        self.assertEqual(
            [int(m[k].sum()) for k in ("all", "plateau", "transition", "06", "07")],
            [999, 949, 50, 499, 500],
        )

    def test_T6_heldout_ignored(self):
        a, _ = bc.partition(self.d)
        x = bc.initial(self.d, a)
        modified = {k: v.copy() for k, v in self.d.items()}
        for k in ("actor_obs", "vae_obs", "action_proxy"):
            modified[k][1021:] += 99
        modified["hit"][:] = False
        y = bc.initial(modified, a)
        for k, v in x.state_dict().items():
            torch.testing.assert_close(v, y.state_dict()[k])

    def test_T7_load(self):
        with tempfile.TemporaryDirectory() as f:
            p = Path(f) / "model.npz"
            a = bc.Actor()
            bc.save(a, p)
            b = bc.load(p)
            for k, v in a.state_dict().items():
                torch.testing.assert_close(v, b.state_dict()[k])

    def test_T8_units_metrics(self):
        a = np.zeros((2, 16))
        a[0, 0] = 2
        a[1, 15] = -4
        m = bc.metrics(a)
        self.assertAlmostEqual(m["legs_rad"], np.sqrt(4 / 24))
        self.assertAlmostEqual(m["wheels_rad_s"], np.sqrt(16 / 8))
        self.assertAlmostEqual(m["axes"][15], np.sqrt(8))
