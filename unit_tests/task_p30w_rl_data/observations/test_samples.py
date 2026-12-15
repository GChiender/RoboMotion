import unittest
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "Tools/p30w_motion"))
from s2r_cycle import policy_rebuild as rb  # noqa:E402


class Samples(unittest.TestCase):
    def test_artifact(self):
        path = HERE / "samples.npz"
        self.assertTrue(path.is_file(), "O1 missing samples.npz for four real turns")
        with np.load(path, allow_pickle=False) as x:
            self.assertEqual(x["actor_obs"].shape, (2020, 53))
            self.assertEqual(x["vae_obs"].shape, (2020, 265))
            self.assertEqual(x["action_proxy"].shape, (2020, 16))
            self.assertEqual(np.unique(x["clip_id"]).tolist(), [4, 5, 6, 7])
            self.assertFalse(
                {"reward", "returns", "log_prob", "value", "done"} & set(x.files)
            )
            h = x["vae_obs"].reshape(-1, 5, 53)
            for key in ["state", "imu", "cmd", "previous_mit"]:
                self.assertTrue((x[key + "_board_ns"] < x["target_board_ns"]).all())
                self.assertTrue(
                    (x["history_" + key + "_ns"] < x["history_target_ns"]).all()
                )
            np.testing.assert_array_equal(h[:, -1], x["actor_obs"])
            for i in range(4, 8):
                z = x["clip_id"] == i
                np.testing.assert_array_equal(h[z][1:, :4], h[z][:-1, 1:])
                np.testing.assert_allclose(
                    h[z][1:, -1, 34:50], 0.25 * x["action_proxy"][z][:-1], rtol=1e-7
                )
                self.assertTrue((np.diff(x["target_index"][z]) == 10).all())
                self.assertTrue((np.sign(h[z][:, -1, -1]) == (-1) ** i).all())
            self.assertTrue(x["hit"][x["plateau"] & (x["clip_id"] >= 6)].all())
            self.assertEqual(int(x["plateau"].sum()), 1882)

    def test_clock(self):
        np.testing.assert_array_equal(
            rb.prior(np.array([1, 2, 3]), np.array([3]), 0, 1), [1]
        )
        with self.assertRaises(ValueError):
            rb.prior(np.array([1, 2, 3]), np.array([5]), 0, 1)
        with self.assertRaises(ValueError):
            rb.prior(np.array([1, 2, 2]), np.array([3]), 0, 1)

    def test_missing_target(self):
        y = np.zeros((22, 16, 7))
        y[:, :, 6] = np.arange(22)[:, None]
        y[1:, :, 0] = 1
        y[11:, :, 0] = 2
        np.testing.assert_array_equal(rb.ticks(y), [1, 11])
        with self.assertRaises(ValueError):
            rb.ticks(np.delete(y, 6, axis=0))

    def test_observation_excludes_current_label(self):
        import build_samples as b

        with (
            np.load(b.SOURCE, allow_pickle=False) as f,
            np.load(HERE / "samples.npz", allow_pickle=False) as pack,
        ):
            raw = dict(f)
            target = pack["target_index"]
            mit = raw["target"]
            idx = target[250]
            before = pack["actor_obs"][250]
            history = pack["vae_obs"][250]
            # Change the current target and all its repeated packets, retaining the event clock.
            mit[idx : target[251], 0, 0] += 0.125
            x, *_ = b.features(raw, 0, dict(state_skip=0, imu_skip=1, cmd_skip=0))
            self.assertFalse(
                np.array_equal(x["action_proxy"][250], pack["action_proxy"][250])
            )
            np.testing.assert_array_equal(x["actor_obs"][250], before)
            np.testing.assert_array_equal(x["vae_obs"][250], history)
            np.testing.assert_allclose(
                x["actor_obs"][251, 34:50],
                pack["actor_obs"][251, 34:50] + np.eye(16)[0] * 0.125,
                atol=1e-7,
            )
