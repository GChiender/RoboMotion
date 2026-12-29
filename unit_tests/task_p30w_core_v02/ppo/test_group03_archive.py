import copy
import math
import unittest
import torch
from group03 import audit, metrics
from group02.run import read
from group03.experiment import STEPS, SNAP


class ArchiveChecks(unittest.TestCase):
    def test_C1_conditional_KL(self):
        old = torch.zeros((2, 16), dtype=torch.float64)
        raw = old.clone()
        new = old.clone()
        new[0, 0] = 0.2
        behavior = torch.distributions.Normal(old, 0.2)
        scalar, analytic = audit.divergence(
            old, new, raw, behavior.log_prob(raw).sum(-1)
        )
        self.assertIsNotNone(analytic)
        torch.testing.assert_close(analytic, torch.tensor([0.5, 0.0], dtype=old.dtype))
        torch.testing.assert_close(
            scalar, torch.tensor([math.exp(-0.5) - 0.5, 0.0], dtype=old.dtype)
        )

    def test_C2_partition(self):
        order = torch.arange(900)
        parts = audit.partition(order)
        self.assertEqual(len(parts), 6)
        self.assertTrue(all(len(x) == 150 for x in parts))
        for x in (order[:-1], order % 899, order + 1):
            with self.assertRaises(ValueError):
                audit.partition(x)

    def test_C3_tamper(self):
        before = read(SNAP / "behavior-0.pt")
        after = read(STEPS / "001.pt")
        grad = [v["exp_avg"] / 0.1 for v in after["opt"]["state"].values()]
        with self.assertRaises(ValueError):
            audit.adam_check(before, after, grad, 1, 0.0001)
        audit.adam_check(before, after, grad, 1, 0.0003)
        broken = copy.deepcopy(after)
        broken["net"]["4.bias"][0] += 0.001
        with self.assertRaises((AssertionError, ValueError)):
            audit.adam_check(before, broken, grad, 1, 0.0003)

    def test_C4_same_inputs(self):
        from group03.replay import REPLAY

        x = read(REPLAY / "g03.pt")["data"]
        wrong = copy.deepcopy(x)
        wrong["shaped"][1, 20, 0] += 0.1
        with self.assertRaises(ValueError):
            metrics.match({"analytic": x, "g02": x, "g03": wrong})

    def test_C5_bias_vs_ripple(self):
        x = torch.tensor([[1.0, 3.0], [-3.0, -1.0]], dtype=torch.float64)
        r = metrics.components(x)
        self.assertEqual(r.get("squared_bias"), 4.0)
        self.assertEqual(r["variance"], 1.0)
        self.assertEqual(r["mse"], 5.0)

    def test_C6_known_gait_wave(self):
        t = torch.arange(150, dtype=torch.float64) * 0.02
        x = (
            2
            + torch.sin(2 * math.pi * 1.9 * t)
            + 0.4 * torch.cos(2 * math.pi * 5.7 * t)
        )
        out = metrics.projection(x[None, :])
        self.assertAlmostEqual(out.get("ripple_fraction", 0), 1.0, places=9)
        self.assertLess(out["residual_mse"], 1e-15)

    def test_C7_ramp_prefix(self):
        import numpy as np
        from group03.temporal import segments

        shaped = np.zeros((2, 3, 3))
        shaped[0, :, 0] = [1, 2, 2]
        shaped[1, :, 2] = [1, 2, 3]
        result = segments(np.array([[2, 1, 1], [1, 2, 1]]), shaped)
        self.assertEqual(result.get("ramp_count"), [1, 2])
        self.assertAlmostEqual(result["ramp_share"], 0.75)
        self.assertAlmostEqual(result["at_target_rmse"], 1.0)
        self.assertAlmostEqual(result["ramp_rmse"], math.sqrt(3))
        zero = segments(np.zeros((2, 3)), np.zeros_like(shaped))
        self.assertIsNone(zero["ramp_share"])
        self.assertIsNone(zero["ramp_rmse"])
        shaped[0, :, 0] = [2, 1, 2]
        with self.assertRaises(ValueError):
            segments(np.ones((2, 3)), shaped)

    def test_C8_forecast_uses_prefix_only(self):
        import numpy as np
        from group03.temporal import forecast

        t = np.arange(250) * 0.02
        y = 1 + 0.3 * np.sin(2 * np.pi * 9.5 * t)
        clean = forecast(y, [1, 2, 3, 5])
        self.assertLess(clean.get("test_mse", 1), 1e-20)
        self.assertAlmostEqual(clean["amp_9_5"], 0.3)
        y[150:] += 0.4
        changed = forecast(y, [1, 2, 3, 5])
        self.assertEqual(changed["coeff"], clean["coeff"])
        self.assertAlmostEqual(changed["test_mse"], 0.16)
        with self.assertRaises(ValueError):
            forecast(y[1:], [5])

    def test_C9_timebase(self):
        import numpy as np
        from group03.temporal import tone

        time = np.arange(500) * 0.005
        time += np.sin(time) * 0.0003
        y = 1.3 + 0.42 * np.cos(2 * np.pi * 9.5 * time)
        out = tone(time, y)
        self.assertAlmostEqual(out.get("amp_9_5", 0), 0.42)
        self.assertAlmostEqual(out["share"], 1)
        for bad in [time[::-1], np.zeros_like(time), time + np.where(time > 0.9, 1, 0)]:
            with self.assertRaises(ValueError):
                tone(bad, y)

    def test_C10_ratio_limits(self):
        k = audit.ratio_stats(torch.tensor([0.79, 0.8, 1.0, 1.2, 1.21]))
        self.assertEqual(k.get("outside"), 2)
        self.assertEqual(k["below"], 1)
        self.assertEqual(k["above"], 1)
        for invalid in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                audit.ratio_stats(torch.tensor([invalid]))

    def test_C11_export_parity(self):
        import io

        r = {"command": [0.1, 0.0, 0.18], "test_value": 0.02}
        report = dict(
            six={"base": {"per_command": [r]}},
            arc_regression={
                "all": {s: {"per_command": [r]} for s in ("analytic", "g02", "g03")}
            },
        )
        txt = 'test,checkpoint,command,test_value,motion\noriginal6,base,"[0.1, 0.0, 0.18]",0.02,\n'
        for code in ("analytic", "g02_r2", "g03_r2"):
            txt += f'arc8,{code},"[0.1, 0.0, 0.18]",0.02,left\n'
        self.assertTrue(metrics.csv_matches(report, io.StringIO(txt)))
        for bad in [
            txt.replace("0.02", "0.1"),
            txt.replace("left", "right"),
            txt[:-12],
            txt + txt,
        ]:
            self.assertFalse(metrics.csv_matches(report, io.StringIO(bad)))

    def test_C12_cost_reconstruction(self):
        import numpy as np
        from group03.objective import costs

        data = dict(
            state=np.zeros((1, 2, 45)),
            velocity=np.zeros((1, 2, 3)),
            shaped=np.zeros((1, 2, 3)),
            stop=np.zeros((1, 6)),
            stop_saturation=np.zeros((1, 16)),
            delta=np.zeros((1, 2, 16)),
            saturation=np.zeros((1, 2, 16)),
        )
        data["state"][0, :, [3, 6]] = math.sqrt(0.5)
        data["state"][0, :, 24] = 0.4
        data["velocity"][0, :, 0] = 0.4
        data["state"][0, 0, 28] = 0.36
        data["velocity"][0, 0, 2] = 0.36
        data["saturation"][0, 0, 2] = 2
        data["delta"][0, :, 0] = 0.001
        data["stop"][0, 2] = 0.015
        data["stop"][0, 5] = 0.03
        data["stop_saturation"][0, 12] = 1
        y = costs(data)
        self.assertIsNotNone(y)
        np.testing.assert_allclose(
            y, [[[1, 0, 1, 0.1 / 16 / 16, 0.05, 0], [1, 0, 0, 0, 0, 1.025]]], atol=1e-14
        )
        data["velocity"][0, 0, 1] += 0.01
        with self.assertRaises((ValueError, AssertionError)):
            costs(data)

    def test_C13_trajectory_scaling(self):
        import numpy as np
        from group03.objective import trajectory_estimate

        x = np.zeros((6, 150))
        x[:3] = 0.01
        x[3:] = -0.03
        report = trajectory_estimate(x)
        self.assertAlmostEqual(report.get("mean_sum", 0), 1.5)
        self.assertAlmostEqual(report["per_episode"][0], -1.5)
        self.assertAlmostEqual(report["per_tick"], 0.01)
        for bad in (x[:, :149], x[:5], x.flatten(), x + float("nan")):
            with self.assertRaises(ValueError):
                trajectory_estimate(bad)

    def test_C14_leg_frequency(self):
        import numpy as np
        from group03.cadence import amplitude, peak

        t = np.arange(405) * 0.02
        z = 2 * np.pi * 2.123 * t
        legs = 3 + np.sin(z[:, None]) * np.tile([-1, 1], 6)
        f = peak(t, legs)
        self.assertAlmostEqual(f.get("hz", 0), 2.123, delta=0.002)
        self.assertAlmostEqual(amplitude(t, 5 + 0.03 * np.cos(z * 5), 2.123 * 5), 0.03)
        for wrong in (np.ones_like(legs), legs[:, :11], legs + float("nan")):
            with self.assertRaises(ValueError):
                peak(t, wrong)

    def test_C15_no_crossing_gap(self):
        import numpy as np
        from group03.cadence import window

        ticks = np.array([0, 2000000, 13000000, 15000000, 17000000], dtype=np.int64)
        values = np.ones((5, 10)) * np.arange(5)[:, None]
        a, b = window(ticks, values, "imu", 13000000, 18000000)
        self.assertEqual(len(a), 3)
        self.assertEqual(b[0, 0], 2)
        with self.assertRaises(ValueError):
            window(ticks, values, "imu", 0, 18000000)
        with self.assertRaises(ValueError):
            window(ticks, values, "imu", 0, 200000000)

    def test_C16_order_and_units(self):
        from group03.cadence import orders, compare_axes
        import numpy as np

        t = np.arange(400) * 0.02
        legs = np.sin(t[:, None] * 4 * math.pi) * np.ones((1, 12))
        wz = (
            1.2
            + 0.013 * np.cos(8 * math.pi * 2 * t)
            + 0.021 * np.sin(10 * math.pi * 2 * t)
        )
        values = orders(t, legs, wz)
        self.assertEqual(values.get("largest"), 5)
        self.assertAlmostEqual(values["amplitude"][3], 0.013, delta=0.0002)
        self.assertAlmostEqual(values["amplitude"][4], 0.021, delta=0.0002)
        q = np.zeros((400, 16))
        d = q.copy()
        d[:100, 2] = -0.6
        d[:, 12] = 2
        r = compare_axes(q, d)
        self.assertAlmostEqual(r["worst_leg_rad"], 0.3)
        self.assertEqual(r["worst_wheel_rad_s"], 2)
        with self.assertRaises(ValueError):
            compare_axes(q, d[:, :12])

    def test_C17_targets_vs_feedback(self):
        import numpy as np
        from group03.tracking import split

        x = np.array([1.0, 2.0])
        a = split(x, x + 3, x - 0.5, x + np.array([0, 2]))
        self.assertEqual(a.get("target_bias"), 3.0)
        self.assertEqual(a["feedback_bias"], 1.5)
        self.assertEqual(a["tracking_bias_delta"], -1.5)
        self.assertEqual(a["feedback_std"], 1.0)
        self.assertAlmostEqual(a["feedback_rmse"], math.sqrt(3.25))
        for invalid in (x[:1], x + float("nan"), x[:, None]):
            with self.assertRaises(ValueError):
                split(x, x, x, invalid)
