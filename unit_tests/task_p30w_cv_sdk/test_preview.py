"""The documented command must work without middleware, camera or robot."""

from pathlib import Path
import json
import subprocess
import sys
import unittest
from tempfile import TemporaryDirectory
from sdk_checks import StockCandidateTests, Feedback, Ordering  # collect supervision checks in the public suite


class PreviewTests(unittest.TestCase):
    def test_public_preview_works_with_stdlib_alone(self):
        source = Path(__file__).resolve().parents[2] / "Tools/p30w_motion"
        # Root is the working directory of -m, not an installed project.
        result = subprocess.run(
            [sys.executable, "-ESB", "-m", "p30w_cv"],
            cwd=source,
            capture_output=True,
            timeout=3,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value["mode"], "preview")
        self.assertEqual(value["arc"], [0.1, 0.0, -0.18])
        self.assertEqual(value["stop"], [0.0, 0.0, 0.0])
        self.assertEqual(value["late_motion_accepted"], False)
        self.assertEqual(value["timeout"], "vision_timeout")

    def test_import_does_not_open_transport_or_load_model(self):
        root = Path(__file__).resolve().parents[2] / "Tools/p30w_motion"
        code = """import sys, threading
def audit(event, args):
    if event.startswith(('socket.', 'subprocess.', 'os.system')):
        raise RuntimeError(event)
sys.addaudithook(audit)
sys.path.insert(0, sys.argv[1])
import p30w_cv
assert threading.active_count() == 1
assert not {'numpy','cv2','latentos_sdk','zenoh','torch'} & sys.modules.keys()
"""
        with TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, "-ISB", "-c", code, str(root)],
                cwd=tmp,
                capture_output=True,
                timeout=3,
                text=True,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_portable_package_runs_as_a_zip_and_imports_outside_the_repo(self):
        from package_sdk import build
        from zipfile import ZipFile

        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "p30w_cv_sdk.zip"
            archive.write_bytes(build())
            self.assertEqual(archive.read_bytes(), build())
            with ZipFile(archive) as bundle:
                self.assertIsNone(bundle.testzip())
                self.assertIn("p30w_cv/README.md", bundle.namelist())
                self.assertFalse(any(name.endswith((".so", ".pyc")) for name in bundle.namelist()))
            code = """import sys
sys.path.insert(0,sys.argv[1])
from p30w_cv import Motion, Limits, BoardState, P30W
assert not {'latentos_sdk','zenoh','numpy','torch'} & sys.modules.keys()
with Motion(limits=Limits(.1,0.,0.,.1)) as m:
    m.stop()
assert m.snapshot().closed and m.snapshot().last.axes==(0.,0.,0.)
"""
            for args in (["-c", code, str(archive)], [str(archive)]):
                res = subprocess.run(
                    [sys.executable, "-ISB", *args],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(json.loads(res.stdout)["mode"], "preview")

    def test_verify_reuse_and_conflicting_outputs(self):
        from package_sdk import publish
        from verify_release import verify
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "preview.zip"
            digest = publish(out)
            inode = out.stat().st_ino
            self.assertEqual(publish(out), digest)
            self.assertEqual(out.stat().st_ino, inode)
            report = verify(out)
            self.assertEqual(report["zip_sha256"], digest)
            self.assertEqual(report["files"], 7)
            self.assertEqual(report["source_replay"]["accepted"], [True,False,False,False])
            self.assertEqual(report["source_replay"]["terminal_frame"], 846)
            different = Path(tmp) / "other.zip"
            data = bytearray(out.read_bytes())
            data[6] ^= 1
            different.write_bytes(data)
            with self.assertRaises(ValueError):
                verify(different)
            with self.assertRaises(FileExistsError):
                publish(different)
            self.assertEqual(different.read_bytes(), data)

    def test_benchmark_counts_frames_and_stops(self):
        from bench_sdk import run, stats
        report = run(2, 2)
        self.assertEqual((report["first"]["n"], report["stop"]["n"]), (4, 2))
        self.assertEqual(stats([3000, 1000, 2000])["p50_us"], 2.)
        with self.assertRaises(ValueError):
            run(0,2)
