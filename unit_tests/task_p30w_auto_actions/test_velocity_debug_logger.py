"""Passive speed logger using the installed codec and an isolated subscriber."""
import contextlib
import gzip
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
import observe_velocity as obs


class DebugLogger(unittest.TestCase):
    def test_velocity_status_and_truncation_survive_without_any_publisher(self):
        obs.sdk.load_vendor()
        from latentos.codec import Se2VelocityCommandData, StatusSnapshot
        import zenoh

        class Transport(contextlib.nullcontext):
            def __enter__(self):
                return self

            def declare_subscriber(self, topic, callback):
                if topic == obs.TOPICS["status"]:
                    data = StatusSnapshot()
                    data.current_group = data.target_group = "locomotion"
                else:
                    data = Se2VelocityCommandData()
                    data.yaw = .065
                data.fill_codec_metadata(3_000_000_000)
                callback(SimpleNamespace(payload=data.encode()))
                if topic == obs.TOPICS["raw"]:
                    callback(SimpleNamespace(payload=data.encode()[:-4]))
                return SimpleNamespace(undeclare=lambda: None)

        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp)
            (scene/"session.json").write_text('{"capture_id":"test-board"}')
            with (patch.object(obs.sdk, "verified_endpoint", return_value=contextlib.nullcontext(("127.0.0.1:10001",lambda: None))),
                  patch.object(zenoh,"open",return_value=Transport()),
                  patch.object(obs.time, "monotonic", side_effect=[1., 3.])):
                path = obs.record(scene, 1)
            with gzip.open(path/"frames.jsonl.gz") as f:
                rows = [json.loads(line) for line in f]
            report = json.loads((path/"manifest.json").read_text())
            self.assertEqual(report["invalid"], {"raw":1, "smoothed":0, "status":0})
            self.assertEqual(report["counts"], {"raw":2, "smoothed":1, "status":1})
            self.assertEqual(rows[0]["board_ns"], 3_000_000_000)
            self.assertEqual(rows[-1]["current_group"], "locomotion")
            self.assertEqual(rows[0]["yaw"], .065)
            self.assertEqual(len(bytes.fromhex(rows[0]["wire_hex"])),49)
