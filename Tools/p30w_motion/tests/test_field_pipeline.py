"""Exercise the official calibration CLI, self-contained bundles and v1 replay."""
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parents[1]


class FieldPipeline(unittest.TestCase):
    def test_frozen_pair_roundtrip_and_legacy_compatibility(self):
        cfg = Path(os.environ.get("P30W_MOTION_CONFIG", Path.home()/".config/robodog-lab/p30w-motion.json"))
        sim = Path(os.environ.get("P30_SIM_PYTHON", Path.home()/"miniconda3/envs/p30-sim2sim/bin/python"))
        if not cfg.is_file() or not sim.is_file():
            self.skipTest("station model configuration unavailable")
        import hashlib
        urdf = Path(json.loads(cfg.read_text())["urdf"])
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            def empty(name):
                source = root / name
                (source/"raw").mkdir(parents=True)
                meta = dict(capture_id=name, source_kind="synthetic", device="test-P30W",
                            urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(), urdf=str(urdf))
                (source/"session.json").write_text(json.dumps(meta))
                (source/"capture.json").write_text(json.dumps(dict(
                    state="incomplete", closed_segments=0, frames={"latentos/imu":0})))
                return source
            def cli(*args):
                return subprocess.run([str(HERE/"motion"), *map(str,args)], text=True, capture_output=True, timeout=60)
            train, test = empty("training"), empty("validation")
            result = root/"calibration"
            fit = cli("calibrate","--train",train,"--validate",test,"--out",result,"--urdf",urdf)
            self.assertEqual(fit.returncode,0,fit.stderr)
            self.assertTrue((result/"profiles.json").is_file(),"missing dual-algorithm output")
            for label in ("现场报告.md","不可测边沿.csv","未配对边沿.csv","断流.jsonl","refined/report.json"):
                self.assertTrue((result/label).is_file(), label)
            with (result/"现场逐轴.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))),16)
            standalone = root/"portable.json"
            standalone.write_bytes((result/"profiles.json").read_bytes())
            good = root/"frozen"
            check = cli("validate","--profile",standalone,"--session",test,"--out",good)
            self.assertEqual(check.returncode,0,check.stderr)
            for label in ("profile.json","report.json","refined/profile.json","refined/report.json",
                          "profiles.json","现场逐轴.csv","不可测边沿.csv"):
                self.assertEqual((result/label).read_bytes(),(good/label).read_bytes(), label)
            refused = root/"refused"
            self.assertNotEqual(cli("validate","--profile",standalone,"--session",train,"--out",refused).returncode,0)
            self.assertFalse(refused.exists())
            # A synthetic bundle must be rejected before starting an external capture.
            capture = root / "mismatched-capture"
            mismatch = cli("record", capture, "--endpoint", "127.0.0.1:1", "--seconds", "1",
                           "--profile", standalone, "--urdf", urdf)
            self.assertNotEqual(mismatch.returncode, 0)
            self.assertIn("来源、设备或 URDF 不匹配", mismatch.stderr)
            self.assertFalse(capture.exists())
            changed = json.loads(standalone.read_text())
            changed["refined"]["parameters"]["FL_hip_joint"]["delay_ms"] = 39.5
            standalone.write_text(json.dumps(changed))
            self.assertNotEqual(cli("validate","--profile",standalone,"--session",test,"--out",refused).returncode,0)
            self.assertFalse(refused.exists())
            legacy = root/"legacy"
            old = cli("validate","--profile",result/"profile.json","--session",test,"--out",legacy)
            self.assertEqual(old.returncode,0,old.stderr)
            self.assertEqual((result/"report.json").read_bytes(),(legacy/"report.json").read_bytes())
            self.assertFalse((legacy/"refined").exists())
            self.assertTrue((legacy/"现场报告.md").exists())


if __name__ == "__main__":
    unittest.main()
