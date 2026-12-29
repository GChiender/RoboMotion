import sys
import unittest
from pathlib import Path
import numpy as np
import subprocess
import tempfile


class CLI(unittest.TestCase):
    def run_cmd(self, *argv):
        return subprocess.run(
            [sys.executable, "-m", "core_v01", *argv], capture_output=True, text=True
        )

    def test_motion_log(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "turn.npz"
            args = [
                "--case",
                "custom",
                "--vx",
                "0.4",
                "--wz",
                "0.36",
                "--save",
                str(path),
            ]
            a = self.run_cmd(*args)
            self.assertEqual(a.returncode, 0, a.stderr)
            self.assertTrue(path.is_file(), a.stdout)
            with np.load(path) as z:
                self.assertEqual(z["mit"].shape, (290, 16, 6))
                self.assertTrue((z["command"][65:215] == [0.4, 0, 0.36]).all())
                self.assertGreater(z["base"][-1, 0], 0.5)
                self.assertGreater(z["yaw"][-1], 0.65)
            before = path.read_bytes()
            self.assertNotEqual(self.run_cmd(*args).returncode, 0)
            self.assertEqual(path.read_bytes(), before)

    def test_no_hardware_or_unbounded_input(self):
        for args in [
            ["--live"],
            ["--case", "custom", "--vx", "1.1"],
            ["--case", "custom", "--wz", "nan"],
        ]:
            self.assertNotEqual(self.run_cmd(*args).returncode, 0)
