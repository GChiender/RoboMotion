import csv
import math
import unittest

import torch
import compare as c


def fixture(cmds):
    n = len(cmds)
    initial = torch.zeros(n, 45, dtype=torch.float64)
    initial[:, 3] = initial[:, 6] = math.sqrt(0.5)
    initial[:, 1] = 1.0
    pose = initial[:, :7].clone()
    pose[:, 1] = 0.999
    state = initial[:, None, :].expand(n, 150, -1).clone()
    state[:, -1, 1] = 1.01
    shaped = (
        torch.tensor(cmds, dtype=torch.float64)[:, None, :].expand(n, 150, -1).clone()
    )
    shaped[:, :, 0] = 0.25
    vel = shaped.clone()
    vel[:, :, :2] += 0.125
    vel[:, :, 2] += 0.25
    observation = torch.zeros(n, 150, 265)
    observation[:, :, -3:] = torch.tensor(cmds)[:, None, :]
    last = torch.arange(150).expand(n, -1) == 149
    return dict(
        sampled=torch.zeros(n, dtype=torch.bool),
        initial=initial,
        initial_active=torch.zeros(n, 16, 6),
        delay_steps=torch.zeros(n, 16),
        state=state,
        observation=observation,
        shaped=shaped,
        velocity=vel,
        saturation=torch.zeros(n, 150, 16, dtype=torch.long),
        stop_saturation=torch.zeros(n, 16, dtype=torch.long),
        stop=torch.zeros(n, 6, dtype=torch.float64),
        reward=-torch.ones(n, 150),
        terminated=last,
        truncated=torch.zeros_like(last),
    ), pose


class Metrics(unittest.TestCase):
    def test_M1_motion_and_stop(self):
        commands = [(0.0, 0.16, 0.0)]
        data, pose = fixture(commands)
        data["saturation"][0, 1, 3] = 1
        data["stop_saturation"][0, 12] = 2
        data["stop"][0, 1] = 0.03
        result = c.rows(data, pose, commands)
        self.assertEqual(len(result), 1)
        row = result[0]
        self.assertAlmostEqual(row["x_request_end_mm"], 10.0)
        self.assertAlmostEqual(row["x_stop_mm"], -1.0)
        self.assertAlmostEqual(row["abs_x_stop_mm"], 1.0)
        self.assertAlmostEqual(row["vx_rmse_m_s"], 0.125)
        self.assertAlmostEqual(row["vy_rmse_m_s"], 0.125)
        self.assertAlmostEqual(row["wz_rmse_rad_s"], 0.25)
        self.assertFalse(row["stop_ok"])
        self.assertEqual(row["clips_by_axis"][3], 1)
        self.assertEqual(row["stop_clips_by_axis"][12], 2)

    def test_M2_paired(self):
        commands = [(v, 0.0, w) for v in (0.1, 0.2, 0.3, 0.4) for w in (0.18, -0.18)]
        table = {}
        for name, errors in [
            ("analytic", [2] * 8),
            ("g01", [1] * 8),
            ("g02", [0, 1, 0, 1, 0, 1, 8, 1]),
        ]:
            data, pose = fixture(commands)
            data["velocity"][:, :, 2] = (
                data["shaped"][:, :, 2] + torch.tensor(errors)[:, None]
            )
            table[name] = c.rows(data, pose, commands)
        summary = c.holdout(table)
        self.assertIn("all", summary)
        self.assertAlmostEqual(summary["all"]["g02"]["mean"][c.WZ], 1.5)
        self.assertAlmostEqual(summary["left"]["g02"]["mean"][c.WZ], 2.0)
        self.assertAlmostEqual(summary["right"]["g02"]["mean"][c.WZ], 1.0)
        self.assertAlmostEqual(summary["all"]["g02_vs_g01"]["mean"][c.WZ], 0.5)
        self.assertAlmostEqual(summary["all"]["g02_vs_analytic"]["mean"][c.WZ], -0.5)
        self.assertAlmostEqual(summary["all"]["g02"]["worst_wz"][c.WZ], 8.0)
        self.assertEqual(summary["all"]["g02_vs_g01"]["wz_improved"], 3)
        self.assertEqual(summary["all"]["g02_vs_g01"]["wz_worse"], 1)
        self.assertEqual(summary["all"]["g02_vs_g01"]["wz_equal"], 4)
        self.assertEqual(len(summary["per_command"]), 8)

    def test_M3_inputs(self):
        commands = [(0.1, 0.0, 0.18), (0.1, 0.0, -0.18)]
        for key in ("observation", "sampled", "terminated", "velocity"):
            data, pose = fixture(commands)
            if key == "observation":
                data[key] = data[key].flip(0)
            elif key == "sampled":
                data[key][0] = True
            elif key == "terminated":
                data[key][1, -1] = False
            else:
                data[key][0, 1, 2] = float("nan")
            with self.assertRaises(ValueError, msg=key):
                c.rows(data, pose, commands)
        for key in ("initial", "delay_steps", "shaped"):
            ref, _ = fixture(commands)
            data, _ = fixture(commands)
            data[key].flatten()[0] += 1.0
            with self.assertRaises(ValueError, msg=key):
                c.aligned(data, ref)


class Regression(unittest.TestCase):
    def test_M4_match_original(self):
        g = c.HERE.parent / "group01"
        commands = [
            (0, 0, 0.36),
            (0, 0, -0.36),
            (0, 0.16, 0),
            (0, -0.16, 0),
            (0.4, 0, 0.36),
            (0.4, 0, -0.36),
        ]
        measured = c.regressions(g, commands, {})
        self.assertEqual(len(measured), 3)
        with (g / "comparison.csv").open(encoding="utf-8-sig") as f:
            old = list(csv.DictReader(f))
        for i, (table, _) in measured.items():
            self.assertEqual(len(table), 6)
            for j, row in enumerate(table):
                for k, v in old[6 * i + j].items():
                    if k not in ("stage", "motion"):
                        self.assertAlmostEqual(
                            row[k], float(v), places=10, msg=(i, j, k)
                        )

    def test_M5_early_stop(self):
        hashes = {}
        result = c.compare_holdout({2: None}, {1: None, 3: None}, [], hashes)
        self.assertEqual(result.get("status"), "missing_accepted_round_2")
        self.assertEqual(hashes, {})
