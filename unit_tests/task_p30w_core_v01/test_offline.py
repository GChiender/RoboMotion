"""Check the public world in a clean interpreter and audit runtime file opens."""

import sys
import unittest
import subprocess


class Offline(unittest.TestCase):
    def test_factory_free(self):
        probe = """
import sys
paths = []
def audit(event, args):
    if event == 'open' and str(args[0]).endswith(('.onnx', 'policy.yaml', 'stand.yaml')):
        paths.append(str(args[0]).split('/')[-1])
sys.addaudithook(audit)
from core_v01.world import World
w = World()
w.step([0.,0.,0.])
print(sorted(set(paths)), 'onnxruntime' in sys.modules)
"""
        res = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stdout.strip(), "[] False")
