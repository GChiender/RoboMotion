import unittest
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("static_092625_audit", Path(__file__).with_name("audit.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class Checks(unittest.TestCase):
    def test_shorter_clock_and_reset(self):
        w = audit.Window(["imu", "state"])
        w.add("imu", 100, 200, False, True)
        w.add("state", 102, 202, False, True)
        w.add("imu", 110, 211, False, True)
        w.add("state", 111, 213, False, True)
        self.assertEqual(w.finish()["longest_ns"], 8)
        w.add("state", 122, 224, True, True)
        self.assertEqual(w.finish()["tail_ns"], 0)
        self.assertEqual(w.finish()["longest_ns"], 8)

    def test_discard_frozen(self):
        w = audit.Window(["imu"])
        w.add("imu", 100, 200, False, False)
        w.add("imu", 110, 210, False, True)
        self.assertEqual(w.finish()["tail_ns"], 0)

    def test_exact_sixty_seconds(self):
        w = audit.Window(["state", "target"])
        for k in w.keys:
            w.add(k, 1, 101, False, True)
        w.add("imu", 300, 400, True, False)
        w.add("state", 60_000_000_001, 60_000_000_101, False, True)
        w.add("target", 60_000_000_000, 60_000_000_101, False, True)
        self.assertFalse(w.finish()["has_60s"])
        w.add("target", 60_000_000_001, 60_000_000_102, False, True)
        self.assertTrue(w.finish()["has_60s"])

    def test_select_second_capture_explicitly(self):
        root, identity, path = audit.source(True)
        self.assertIn("092827",root.name)
        self.assertEqual(identity, "f5e7ae85e03f4626ad52a6aa0368d212")
        self.assertEqual(path.name, "audit_092827.json")
