import contextlib
import fcntl
import importlib.util
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "Tools/p30w_motion/原厂动作采集.py"


def load():
    if not APP.exists():
        return None
    spec = importlib.util.spec_from_file_location("p30w_automatic", APP)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(APP.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod


class Runner(unittest.TestCase):
    def setUp(self):
        self.mod = load()
        self.assertIsNotNone(self.mod, "缺少可运行的原厂补录入口")
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.s = Path(t.name)
        self.cap = "scene-a"
        self.mono = time.monotonic_ns()
        self.wall = time.time_ns()
        self.meta = dict(
            boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            capture_id=self.cap,
            device="P30W-C0-HW0D3",
            source_kind="real",
            transport="pinned_ssh",
        )
        self.put("session.json", self.meta)
        self.put(
            "capture.json",
            dict(
                state="recording",
                ready=True,
                transport_up=True,
                updated_mono_ns=self.mono,
                last_seen_mono_ns={
                    t: self.mono for t in (*self.mod.CLIPS.TOPICS, self.mod.SE2)
                },
            ),
        )
        self.put(
            "三路严格稳定监测/当前状态.json",
            dict(
                session_id=self.cap,
                checked_unix_ns=self.wall,
                window_s=61,
                telemetry_fresh=True,
                capture_alive=True,
                ready_60s=True,
                last_faults=[],
            ),
        )
        self.put(
            "同步影像/时间对齐/实时核对.json",
            dict(
                checked_host_unix_ns=self.wall,
                cameras={
                    c: {"indexed": 5, "counts": {"matched": 5}}
                    for c in ("video0", "video2")
                },
            ),
        )
        for c in ("video0", "video2"):
            self.put(
                f"同步影像/{c}/0000001.jsonl",
                dict(host_rx_mono_ns=self.mono, jpeg_markers=True, board_unix_ns=1),
            )
        lock = (self.s / "record.lock").open("a")
        self.addCleanup(lock.close)
        fcntl.flock(lock, fcntl.LOCK_EX)

    def put(self, path, data):
        p = self.s / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data) + "\n")

    def target(self, *args):
        return self.mod.run_trial(self.s, "后退", *args)

    def test_short_window_keeps_running_but_new_journal_events_abort(self):
        path = self.s / "三路严格稳定监测/当前状态.json"
        gate = json.loads(path.read_text())
        gate.update(ready_60s=False, window_s=0.1, last_faults=[])
        self.put(path.relative_to(self.s), gate)

        @contextlib.contextmanager
        def connector(_):
            class Controller:
                def check_locomotion(self):
                    pass

            yield Controller()

        for journal, event, topic in [
            ("events.jsonl", "udp_sequence_discontinuity", self.mod.CLIPS.TOPICS[0]),
            ("events.jsonl", "queue_loss", self.mod.CLIPS.TOPICS[1]),
            ("tunnel.jsonl", "ssh_down", None),
        ]:
            with self.subTest(journal=journal, event=event):
                self.put(
                    journal,
                    dict(
                        event=event, topic=topic, host_mono_ns=self.mono - 100_000_000
                    ),
                )

                def execute(action, ctrl, health, log):
                    health()
                    with (self.s / journal).open("a") as rows:
                        rows.write(
                            json.dumps(
                                dict(
                                    event=event,
                                    topic=topic,
                                    host_mono_ns=time.monotonic_ns(),
                                )
                            )
                            + "\n"
                        )
                    with self.assertRaises(ValueError):
                        health()
                    return {"verified": True}

                self.target(connector, execute)

    def test_new_published_fault_still_aborts(self):
        path = self.s / "三路严格稳定监测/当前状态.json"
        gate = json.loads(path.read_text())
        gate.update(ready_60s=False, window_s=0.1, last_faults=[{"host_ns": self.mono}])
        self.put(path.relative_to(self.s), gate)
        with self.assertRaises(ValueError):
            self.mod.health(self.s, self.s, opening=False, after_ns=self.mono)

    def test_health_requires_live_gate_and_both_cameras(self):
        self.assertEqual(self.mod.choose_source(self.s), self.s)
        (self.s / "同步影像/video2/0000001.jsonl").unlink()
        with self.assertRaises(ValueError):
            self.mod.choose_source(self.s)

    def test_open_marker_blocks_before_sdk(self):
        self.put(
            "markers.jsonl", dict(name="左横移_001", event="start", host_mono_ns=1)
        )

        def forbidden(*a):
            self.fail("连接了控制端")

        with self.assertRaises(ValueError):
            self.target(forbidden, forbidden)

    def test_invalid_or_wrong_gate_blocks_sdk(self):
        p = self.s / "三路严格稳定监测/当前状态.json"
        for update in (
            {"window_s": 0},
            {"window_s": -0.1},
            {"window_s": float("nan")},
            {"window_s": float("inf")},
            {"telemetry_fresh": False},
            {"session_id": "other"},
            {"checked_unix_ns": self.wall - 4_000_000_000},
        ):
            old = json.loads(p.read_text())
            self.put(str(p.relative_to(self.s)), dict(old, **update))
            with self.assertRaises(ValueError):
                self.target(lambda *_: self.fail("连接了控制端"), None)
            self.put(str(p.relative_to(self.s)), old)

    def test_interrupted_run_preserves_log_and_end(self):
        @contextlib.contextmanager
        def connector(_):
            class C:
                def check_locomotion(self):
                    return None

            yield C()

        def execute(action, ctrl, health, log):
            health()
            log(
                dict(
                    event="sent",
                    phase="pre",
                    x=0,
                    y=0,
                    yaw=0,
                    host_mono_ns=time.monotonic_ns(),
                    host_unix_ns=time.time_ns(),
                )
            )
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.target(connector, execute)
        (trial,) = list((self.s / "自动补录").iterdir())
        meta = json.loads((trial / "trial.json").read_text())
        self.assertEqual(meta["execution_status"], "interrupted")
        self.assertGreater(meta["end_ns"], meta["start_ns"])
        self.assertIn('"sent"', (trial / "commands.jsonl").read_text())
        rows = [
            json.loads(l) for l in (self.s / "markers.jsonl").read_text().splitlines()
        ]
        self.assertEqual([r["event"] for r in rows], ["start", "end"])

    def test_sequence_and_overlap_with_manual(self):
        self.put("markers.jsonl", dict(name="后退_001", event="start", host_mono_ns=1))
        with (self.s / "markers.jsonl").open("a") as f:
            f.write(
                json.dumps(dict(name="后退_001", event="end", host_mono_ns=2)) + "\n"
            )

        @contextlib.contextmanager
        def connector(_):
            class C:
                def check_locomotion(self):
                    pass

            yield C()

        def execute(action, ctrl, health, log):
            with self.assertRaises(ValueError):
                self.target(connector, execute)
            return {"test": True}

        out = self.target(connector, execute)
        self.assertEqual(out.name, "后退_002")
        self.assertEqual(
            json.loads((out / "trial.json").read_text())["execution_status"], "finished"
        )

    def test_recover_logs_only_to_last_recorded_stamp(self):
        source = self.mod.choose_source(self.s)
        trial, rec = self.mod.reserve(self.s, source, "后退")
        t = rec["start_ns"] + 300_000
        with (trial / "commands.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(
                        event="send_attempt",
                        host_mono_ns=t,
                        host_unix_ns=rec["start_unix_ns"] + 300_000,
                    )
                )
                + "\n"
            )
            f.write('{"incomplete":')
        self.mod.prepare_export(self.s, trial)
        recovered = json.loads((trial / "trial.json").read_text())
        self.assertEqual(recovered["end_ns"], t + 1)
        self.assertEqual(recovered["execution_status"], "interrupted")
        self.assertIn("停稳时刻未知", recovered["reason"])
        stat = (trial / "trial.json").stat()
        self.mod.prepare_export(self.s, trial)
        self.assertEqual((trial / "trial.json").stat().st_mtime_ns, stat.st_mtime_ns)


if __name__ == "__main__":
    unittest.main()
