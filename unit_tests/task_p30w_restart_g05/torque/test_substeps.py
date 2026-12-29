"""Physical restart cases and queued drive regression. No device access."""

from copy import deepcopy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from support_runs import HERE, ZERO, Candidate, CONFIG, World, cd
from torque.substeps import measure


def old_case(shape):
    source = HERE / "carrier_scan/lead_check" / f"{shape}_carrier_as_is.npz"
    w = cd.physical(World(controller=Candidate(**CONFIG["carrier"])), 0.9)
    with np.load(source, allow_pickle=False) as old:
        for _ in range(65):
            w.step(ZERO, "stand")
        for v in old["before"]:
            w.step((0.0, 0.0, v))
        return w, old["after"]


class Torque(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "trace.csv"

    def test_step_resolves_clip_instead_of_tick(self):
        w, after = old_case("step")
        r = measure(w, after, self.path)
        # The archived 20 ms bin sees 25 of 40 substeps clipped. Need all 40.
        self.assertEqual(r["substeps"], 960)
        self.assertEqual(r["first_clip_axis"], "RL_calf_joint")
        self.assertGreaterEqual(r["first_clip_ms"], 380.0)
        self.assertLess(r["first_clip_ms"], 400.0)
        self.assertEqual(r["first_clip_ms"], 380.0)
        self.assertEqual((r["clips"], r["lh_calf_clips"]), (64, 64))
        self.assertAlmostEqual(r["lh_calf_min_margin_nm"], -3.6811535302049094)
        with self.path.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 960)
        self.assertEqual(float(rows[-1]["t_ms"]), 479.5)
        self.assertEqual(float(rows[760]["lh_calf_sent_nm"]), 110.0)
        self.assertAlmostEqual(float(rows[760]["lh_calf_demand_nm"]), 112.008719857)
        self.assertEqual((rows[760]["FL_N"], rows[760]["RR_N"]), ("0.0", "0.0"))
        self.assertGreater(float(rows[760]["RL_N"]), float(rows[760]["FR_N"]))
        with self.path.with_name("trace_ticks.csv").open(encoding="utf-8-sig") as f:
            bins = list(csv.DictReader(f))
        self.assertEqual(len(bins), 24)
        self.assertEqual(int(bins[19]["lh_calf_clips"]), 25)
        with np.load(HERE / "carrier_scan/lead_check/step_carrier_as_is.npz") as old:
            for k, row in enumerate(bins):
                self.assertEqual(int(row["clips"]), old["clips"][k].sum())
                for j, leg in enumerate(("FL", "FR", "RL", "RR")):
                    self.assertEqual(float(row[leg + "_N"]), old["load"][k, j])
            np.testing.assert_array_equal(w.data.qpos, old["pos"][24])

    def test_smooth_does_not_inherit_step_failure(self):
        w, after = old_case("smooth")
        r = measure(w, after, self.path)
        self.assertEqual(r["clips"], 0)
        self.assertIsNone(r["first_clip_ms"])
        self.assertIsNone(r["first_clip_axis"])
        self.assertAlmostEqual(r["lh_calf_min_margin_nm"], 2.132978196)
        self.assertEqual(r["lh_calf_min_ms"], 380.0)

    def test_prior_pending_commands_and_callback_survive(self):
        # Longer-than-one-frame synthetic drive to exercise pending entries,
        # independent of the unchanged 4 ms hip delays in the two old cases.
        w = World(controller=Candidate(**CONFIG["carrier"]), delays_ms=np.full(16, 30))
        w.step((0.0, 0.0, -1.3))
        self.assertTrue(w.pending)
        initial, queued = w.active.copy(), w.mit.copy()
        self.assertFalse(np.array_equal(initial, queued))
        plain = deepcopy(w)
        after = [-1.3, -1.3]
        first = plain.step((0.0, 0.0, after[0]))
        plain.step((0.0, 0.0, after[1]))
        times = []

        def watch(m, d):
            times.append(d.time)

        w.contact_callback = watch
        measure(w, after, self.path, ticks=2)
        self.assertIs(w.contact_callback, watch)
        self.assertEqual(len(times), 80)
        self.assertEqual(times[-1], plain.data.time)
        for key in ("qpos", "qvel", "ctrl", "qacc_warmstart"):
            np.testing.assert_array_equal(
                getattr(w.data, key), getattr(plain.data, key)
            )
        for key in (
            "gyro",
            "down",
            "q_sample",
            "dq_sample",
            "active",
            "mit",
            "saturation",
        ):
            np.testing.assert_array_equal(getattr(w, key), getattr(plain, key))
        for a, b in zip(w.pending, plain.pending, strict=True):
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y)
        with np.load(self.path.with_name("trace_raw.npz"), allow_pickle=False) as z:
            for start, end, expected in [
                (0, 20, initial),
                (20, 60, queued),
                (60, 80, first),
            ]:
                active = z["active"][start:end]
                np.testing.assert_array_equal(
                    active, np.broadcast_to(expected, active.shape)
                )
            self.assertEqual(z["q"].shape, (80, 16))
            np.testing.assert_array_equal(
                z["sent"],
                np.clip(z["demand"], -z["active"][:, :, 5], z["active"][:, :, 5]),
            )

    def test_invalid_window_does_not_advance(self):
        w = World(controller=Candidate())
        for cmd, n in [([], 0), ([0], 2), ([np.nan], 1), ([[0]], 1)]:
            with (
                self.subTest(cmd=cmd, n=n),
                self.assertRaisesRegex(ValueError, "finite yaw"),
            ):
                measure(w, cmd, self.path, ticks=n)
            self.assertEqual(w.tick, 0)
            self.assertFalse(self.path.exists())

    def test_callback_restored_on_error(self):
        def fail(m, d):
            raise RuntimeError("existing tap failed")

        w = World(controller=Candidate())
        w.contact_callback = fail
        with self.assertRaisesRegex(RuntimeError, "existing tap failed"):
            measure(w, [0], self.path, ticks=1)
        self.assertIs(w.contact_callback, fail)
        self.assertFalse(self.path.exists())

    def test_old_evidence_does_not_consume_a_tick(self):
        self.path.with_name("trace_raw.npz").write_bytes(b"saved")
        w = World(controller=Candidate())
        with self.assertRaises(FileExistsError):
            measure(w, [0], self.path, ticks=1)
        self.assertEqual(w.tick, 0)
        self.assertFalse(self.path.exists())

    def test_smooth_first_clip_is_inside_its_20ms_bin(self):
        w, after = old_case("smooth")
        r = measure(w, after, self.path, ticks=102)
        self.assertEqual(r["first_clip_axis"], "FR_thigh_joint")
        self.assertEqual(r["first_clip_ms"], 2035.5)
        self.assertEqual(r["clips"], 9)
        self.assertAlmostEqual(r["first_demand_nm"], -110.18419115863382)
        self.assertEqual(r["first_sent_nm"], -110.0)
        with np.load(self.path.with_name("trace_raw.npz"), allow_pickle=False) as z:
            # Only hips retain the prior drive for the first 4 ms.
            np.testing.assert_array_equal(z["active"][40, :4], z["requested"][0, :4])
            np.testing.assert_array_equal(z["active"][47, :4], z["requested"][0, :4])
            np.testing.assert_array_equal(z["active"][48, :4], z["requested"][1, :4])
            np.testing.assert_array_equal(z["active"][40, 4:], z["requested"][1, 4:])
