import contextlib
import fcntl
import json
import sys
import tempfile
import sqlite3
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
import auto_action_prepare as prep


class PrepareTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.session = Path(temp.name) / "session"
        self.session.mkdir()
        decoder = Path(temp.name) / "Tools/p30w_motion/prepare.py"
        decoder.parent.mkdir(parents=True)
        decoder.write_text("# offline fixture")
        self.capture_id = "1a" * 16
        (self.session / "session.json").write_text(
            json.dumps({"capture_id": self.capture_id, "boot_id": "fixture-boot"})
        )
        (self.session / "capture.json").write_text(
            json.dumps(
                {
                    "ready": True,
                    "transport_up": True,
                    "state": "recording",
                    "updated_mono_ns": time.monotonic_ns(),
                }
            )
        )
        self.fake = contextlib.nullcontext(("127.0.0.1:3000", lambda: None))

    def test_health_reads_both_real_files_and_current_id(self):
        now = time.monotonic_ns()
        wall = time.time_ns()
        root = self.session
        (root / prep.GATE).mkdir()
        (root / prep.INDEX).mkdir(parents=True)
        (root / prep.GATE / "当前状态.json").write_text(
            json.dumps(
                dict(
                    session_id=self.capture_id,
                    telemetry_fresh=True,
                    checked_unix_ns=wall,
                )
            )
        )
        (root / prep.INDEX / "实时核对.json").write_text(
            json.dumps(
                dict(
                    checked_host_unix_ns=wall,
                    cameras={
                        c: {"counts": {"matched": 1}} for c in ["video0", "video2"]
                    },
                )
            )
        )
        for name in (".index.lock", ".board-index.lock"):
            f = (root / prep.INDEX / name).open("a")
            self.addCleanup(f.close)
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with sqlite3.connect(root / prep.INDEX / "逐帧IMU.sqlite3") as con:
            con.execute("CREATE VIEW frame_imu_board AS SELECT 1")
        for cam in ("video0", "video2"):
            p = root / prep.IMAGES / cam
            p.mkdir()
            (p / "0000001.mjpg").write_bytes(b"JPEG")
            (p / "0000001.jsonl").write_text(
                json.dumps(
                    dict(
                        host_rx_mono_ns=now,
                        board_unix_ns=wall,
                        jpeg_markers=True,
                        offset_bytes=0,
                        length_bytes=4,
                    )
                )
                + "\n"
            )
        self.assertTrue(prep.running_inputs(root))
        (root / prep.IMAGES / "video2" / "0000001.mjpg").write_bytes(b"")
        self.assertFalse(prep.running_inputs(root))

    def test_partial_scene_is_untouched(self):
        p = self.session / "同步影像"
        p.mkdir()
        sample = p / "0000001.mjpg"
        sample.write_bytes(b"old")
        with patch.object(
            prep, "verified_endpoint", return_value=self.fake, create=True
        ):
            with self.assertRaisesRegex(RuntimeError, "已有"):
                prep.prepare_capture(self.session)
        self.assertEqual(sample.read_bytes(), b"old")

    def test_existing_healthy_pipeline_is_idempotent(self):
        with (
            patch.object(prep, "verified_endpoint", return_value=self.fake),
            patch.object(prep, "running_inputs", return_value=True),
            patch.object(prep.subprocess, "run") as run,
        ):
            self.assertEqual(
                prep.prepare_capture(self.session)["status"], "already_recording"
            )
            run.assert_not_called()

    def test_sha_mismatch_before_writing(self):
        fake = self.session / "未核验样板"
        with patch.object(prep, "TEMPLATE", fake):
            for rel in prep.HASHES:
                p = fake / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"wrong")
            with self.assertRaisesRegex(RuntimeError, "SHA"):
                prep.template_files()
        self.assertFalse((self.session / "同步影像").exists())

    def test_plan_scoped_to_new_session(self):
        files = prep.template_files()
        self.assertEqual(len(files), 5)
        prep.install_files(self.session, files)
        self.assertFalse(list(self.session.rglob("*.sqlite3")))
        self.assertFalse(list(self.session.rglob("当前状态.json")))
        args = prep.commands(self.session, Path("/tmp/fresh-ctl"), "example@new-peer")
        self.assertEqual(args["camera"][-2:], ["/tmp/fresh-ctl", "example@new-peer"])
        for recipe in args.values():
            self.assertTrue(str(recipe[2]).startswith(str(self.session) + "/"))
        self.assertNotIn(b"example@fe80:", (self.session / prep.REC).read_bytes())
        self.assertIn("--follow", args["board"])
        self.assertNotIn("--proof", args["board"])

    def test_owned_retry_preserves_original_and_refills_missing_helper(self):
        scripts = prep.template_files()
        prep.install_files(self.session, scripts)
        p = self.session / prep.IMAGES / "video0" / "0000009.mjpg"
        p.parent.mkdir()
        p.write_bytes(b"first recording")
        (self.session / prep.PAIR).unlink()
        prep.install_files(self.session, scripts)
        self.assertEqual((self.session / prep.PAIR).read_bytes(), scripts[prep.PAIR])
        self.assertEqual(p.read_bytes(), b"first recording")

    def test_tampered_or_foreign_owned_record_is_rejected(self):
        scripts = prep.template_files()
        prep.install_files(self.session, scripts)
        (self.session / prep.REC).write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "脚本"):
            prep.install_files(self.session, scripts)
        (self.session / "session.json").write_text(
            json.dumps(dict(capture_id="new", boot_id="new"))
        )
        with self.assertRaisesRegex(RuntimeError, "场次"):
            prep.install_files(self.session, scripts)

    def test_supervised_capture_closes_strict_then_board_after_parent_end(self):
        from unittest.mock import MagicMock

        started = []

        def launch(args):
            started.append(args)
            proc = MagicMock()
            proc.poll.return_value = None
            return proc

        def finish_parent(_):
            p = self.session / "capture.json"
            state = json.loads(p.read_text())
            state["state"] = "completed"
            p.write_text(json.dumps(state))

        with (
            patch.object(prep, "verified_endpoint", return_value=self.fake),
            patch.object(prep, "camera_users", return_value=[]),
            patch.object(
                prep,
                "ssh_camera_target",
                return_value=(Path("/tmp/offline-control"), "example@offline"),
            ),
            patch.object(prep, "db_has", return_value=True),
            patch.object(prep.subprocess, "Popen", side_effect=launch),
            patch.object(prep.subprocess, "run") as once,
            patch.object(prep.time, "sleep", side_effect=finish_parent),
        ):
            prep.supervise(self.session, runtime=self.session.parent)
        self.assertEqual(
            [Path(a[2]).name for a in started],
            ["pair_frames.py", "record_uvc.py", "monitor.py", "board_time.py"],
        )
        self.assertEqual(
            [Path(call.args[0][2]).name for call in once.call_args_list],
            ["pair_frames.py", "board_time.py"],
        )
        self.assertTrue(
            all("--follow" not in call.args[0] for call in once.call_args_list)
        )

    def test_existing_camera_blocks_start(self):
        with (
            patch.object(prep, "verified_endpoint", return_value=self.fake),
            patch.object(prep, "camera_users", return_value=["旧场录像"]),
            patch.object(prep.subprocess, "run") as run,
        ):
            with self.assertRaisesRegex(RuntimeError, "录像"):
                prep.prepare_capture(self.session)
            run.assert_not_called()

    def test_simulated_new_start_spawns_supervisor_only(self):
        with (
            patch.object(prep, "verified_endpoint", return_value=self.fake),
            patch.object(prep, "camera_users", return_value=[]),
            patch.object(prep, "running_inputs", side_effect=[False, True]),
            patch.object(prep.subprocess, "run") as run,
        ):
            self.assertEqual(prep.prepare_capture(self.session)["status"], "recording")
            self.assertIn("--supervise", run.call_args_list[0].args[0])
            self.assertIn(str(self.session), run.call_args_list[0].args[0])
            self.assertFalse((self.session / "同步影像").exists())


if __name__ == "__main__":
    unittest.main()
