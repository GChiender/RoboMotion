"""SR10 F1–F3 offline fixture checks with a pinned development capture."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import fixture
from fixture import prepare

SOURCE = (Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01')
MS = 1_000_000
LEGS = np.delete(np.arange(16), [3, 7, 11, 15])


class ClosedFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.streams = fixture.synthesize(SOURCE)

    def test_provenance(self):
        self.assertEqual(self.meta.get("source_kind"), "synthetic")
        self.assertTrue(self.meta["synthetic"])
        self.assertFalse(self.meta["eligible_for_validation"])
        parent = json.loads((SOURCE / "输入/A.json").read_bytes())
        self.assertEqual(self.meta["donor_sha256"], parent["native_sha256"])
        self.assertNotEqual(self.meta["capture_id"], parent["capture_id"])
        self.assertEqual(self.meta["urdf_sha256"], parent["urdf_sha256"])

    def test_wrong_donor_and_overwrite_refused(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(FileExistsError):
                fixture.write(out, self.meta, self.streams)
            (out / "输入").mkdir()
            (out / "输入/A.npz").write_bytes(b"wrong")
            (out / "输入/A.json").write_bytes((SOURCE / "输入/A.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "SHA"):
                fixture.synthesize(out)

    def test_clock_heartbeat_groups_and_hold(self):
        self.assertEqual(set(self.streams), {"target", "state", "imu"})
        for kind, (time, frames) in self.streams.items():
            period = 5 if kind == "imu" else 2
            self.assertTrue(np.all(np.diff(time) == period * MS))
            self.assertEqual(len(time), 129_950 // period)
            if kind != "imu":
                self.assertTrue(np.all(frames[:, :, -1] == (np.arange(len(time)) % 200)[:, None]))
        t, x = self.streams["target"]
        s, y = self.streams["state"]
        u, z = self.streams["imu"]
        self.assertTrue(np.all((t < s) & (s < t + 2 * MS)))
        edges = np.diff(np.r_[0, (x[:, 0, 3] > 0).astype(int)])
        rises, releases = t[edges > 0], t[edges < 0]
        self.assertEqual(len(rises), 5)
        self.assertEqual(len(releases), 5)
        self.assertGreaterEqual(rises[0] - t[0], 2200 * MS)
        self.assertGreaterEqual(t[-1] - releases[-1], 2200 * MS)
        self.assertTrue(np.all(rises[1:] - releases[:-1] >= 4500 * MS))
        self.assertTrue(np.all(x[x[:, 0, 3] == 0][:, LEGS, 4] == 5))
        for rise in rises:
            h, k = rise + 9004 * MS, rise + 14200 * MS
            hold = x[(t >= h) & (t < k)][:, LEGS, 0]
            self.assertGreaterEqual(len(hold), 2550)
            self.assertTrue(np.allclose(hold, np.tile([0, .8, -1.5], 4), rtol=0, atol=1e-10))
            motion = y[(s >= h) & (s < k)][:, LEGS, 1]
            self.assertLessEqual(np.abs(motion).max(), .02)
            self.assertGreater(np.ptp(motion, axis=0).min(), 0)
            self.assertGreater(np.ptp(z[(u >= h) & (u < k), :6], axis=0).min(), 0)

    def test_donor_waveform(self):
        self.assertIn("target", self.streams)
        with np.load(SOURCE / "输入/A.npz", allow_pickle=False) as w:
            x = self.streams["target"][1]
            np.testing.assert_array_equal(x[1250:5752, :, :6], w["raw_target"][17251:21753, :, :6])
            np.testing.assert_array_equal(x[8350:11742, :, :6], w["raw_target"][22351:25743, :, :6])
            np.testing.assert_array_equal(self.streams["state"][1][1250:5752, :, 0], w["q"][17240:21742])
            np.testing.assert_array_equal(self.streams["imu"][1][500:2300], w["raw_imu"][6898:8698])

    def test_closed_codec_roundtrip(self):
        self.assertIn("imu", self.streams)
        streams = {kind: (t[t < t[0]+7304*MS], v[t < t[0]+7304*MS]) for kind, (t,v) in self.streams.items()}
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "fixture"
            fixture.write(out, self.meta, streams)
            status = json.loads((out / "capture.json").read_bytes())
            self.assertEqual((status["state"], status["closed_segments"]), ("completed", 2))
            paths = sorted((out / "raw").iterdir())
            self.assertEqual([f.name for f in paths], ["000001.jsonl.gz", "000002.jsonl.gz"])
            events = prepare.session_events(out, False)
            self.assertEqual((events[0]["event"], events[-1]["event"]), ("capture_start", "capture_stop"))
            counts, rows = Counter(), {k: [] for k in streams}
            last = status["start_mono_ns"]
            for kind, (stamp, wall, mono, data) in prepare.packets(paths, None, None, {}, counts):
                self.assertGreater(mono, last)
                self.assertEqual(wall - mono, status["start_unix_ns"] - status["start_mono_ns"])
                last = mono
                self.assertEqual(stamp, streams[kind][0][len(rows[kind])])
                rows[kind].append(data)
            self.assertLess(last, status["stop_mono_ns"])
            self.assertEqual(counts, Counter(status["frames"]))
            for kind in rows:
                np.testing.assert_array_equal(rows[kind], streams[kind][1])
