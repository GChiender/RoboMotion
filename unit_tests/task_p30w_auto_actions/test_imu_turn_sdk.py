"""An isolated Zenoh transport delivers original P30W wire frames to the SDK callback."""

from contextlib import contextmanager
import gzip
import inspect
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
import auto_action_sdk as sdk


class YawSdkTests(unittest.TestCase):
    def setUp(self):
        sdk.load_vendor()
        from latentos.codec import ImuData

        self.codec = ImuData

    def message(self, stamp, angle):
        m = self.codec()
        m.fill_codec_metadata(stamp)
        m.quaternion.z = math.sin(angle / 2)
        m.quaternion.w = math.cos(angle / 2)
        m.angular_velocity.z = 0.2
        return m

    def test_decode_xyzw_for_yaw_and_reject_malformed(self):
        self.assertTrue(
            hasattr(sdk, "decode_imu_heading"), "missing P30W heading decoder"
        )
        for angle in (math.pi - 0.01, -math.pi + 0.01, 0.51):
            m = self.message(37, angle)
            m.quaternion.z *= -1.001
            m.quaternion.w *= -1.001
            t, yaw, wz = sdk.decode_imu_heading(m.encode())
            self.assertEqual((t, wz), (37, 0.2))
            self.assertAlmostEqual(yaw, angle)
        m = self.message(37, 0.5)
        for blob in (b"", b"\0" * len(m.encode()), m.encode() + b"x", m.encode()[:-1]):
            with self.assertRaises(ValueError):
                sdk.decode_imu_heading(blob)
        for component, attr, bad in (
            ("quaternion", "send_time_ns", 9),
            ("acceleration", "schema_version", 0),
            ("quaternion", "x", 2.0),
            ("angular_velocity", "x", math.nan),
            ("acceleration", "z", math.inf),
            ("quaternion", "w", 0.0),
        ):
            m = self.message(37, 0)
            setattr(getattr(m, component), attr, bad)
            with self.assertRaises(ValueError):
                sdk.decode_imu_heading(m.encode())
        m = self.message(37, 0)
        m.quaternion.w = m.quaternion.y = math.sqrt(0.5)
        with self.assertRaises(ValueError):
            sdk.decode_imu_heading(m.encode())

    @contextmanager
    def fixture(self, session, now):
        import zenoh

        net = MagicMock()
        sub = {}

        def subscribe(topic, callback):
            sub[topic] = callback
            return MagicMock()

        net.declare_subscriber.side_effect = subscribe

        @contextmanager
        def tunnel(_session):
            yield "127.0.0.1:12345", lambda **kwargs: None

        with (
            patch.object(zenoh, "open", return_value=net),
            patch.object(sdk, "verified_endpoint", tunnel),
            patch.object(sdk.time, "monotonic_ns", side_effect=lambda: now[0]),
            sdk.open_controller(session, with_imu=True) as ctl,
        ):
            yield ctl, sub
            net.get.assert_not_called()
            net.declare_publisher.return_value.put.assert_not_called()

    def test_live_frames_clock_alignment_reordering_and_freshness(self):
        self.assertIn("with_imu", inspect.signature(sdk.open_controller).parameters)
        board = 1_800_000_000_000_000_000
        host = 10_000_000_000
        now = [host]
        with tempfile.TemporaryDirectory() as root:
            s = Path(root)
            (s / "raw").mkdir()
            anchor = self.message(board, 0).encode().hex()
            with gzip.open(s / "raw/000001.jsonl.gz", "wt") as f:
                f.write(json.dumps([1, host, "latentos/imu", anchor]) + "\n")
            with self.fixture(s, now) as (ctl, funcs):
                self.assertEqual(set(funcs), {sdk.SELECTED, "latentos/imu"})
                self.assertIsNone(ctl.latest_imu())

                def post(t):
                    funcs["latentos/imu"](
                        SimpleNamespace(payload=self.message(t, 1.0).encode())
                    )

                now[0] += 5_000_000
                post(board + 5_000_000)
                t, b, y, w = ctl.latest_imu()
                self.assertEqual((t, b, w), (now[0], board + 5_000_000, 0.2))
                self.assertAlmostEqual(y, 1.0)
                for delta in (0, 5_000_000, 2_005_000_000):
                    post(board + delta)
                    self.assertIsNone(ctl.latest_imu())
                now[0] += 5_000_000
                post(board + 10_000_000)
                self.assertIsNotNone(ctl.latest_imu())
                now[0] += 3_000_000_000
                self.assertIsNone(ctl.latest_imu())
                post(board + 15_000_000)
                self.assertIsNone(ctl.latest_imu())

    def test_partial_and_newly_rolled_shards_only_anchor_to_recent_complete_rows(self):
        board, host = 1_801_000_000_000_000_000, 20_000_000_000
        encoded = self.message(board, 0).encode().hex()
        row = json.dumps([1, host, "latentos/imu", encoded]).encode() + b"\n"
        with tempfile.TemporaryDirectory() as root:
            s = Path(root)
            (s / "raw").mkdir()
            complete = s / "raw/000005.jsonl.gz"
            with gzip.open(complete, "wb") as f:
                f.write(row)
            partial = s / "raw/000006.jsonl.gz.partial"
            partial.write_bytes(b"")
            with patch.object(sdk.time, "monotonic_ns", return_value=host + 100_000_000):
                self.assertEqual(sdk._imu_clock_reference(s), (host, board))
                complete.unlink()
                compressor = zlib.compressobj(wbits=31)
                prefix = compressor.compress(row + b"[1,2,") + compressor.flush(zlib.Z_SYNC_FLUSH)
                partial.write_bytes(prefix)
                self.assertEqual(sdk._imu_clock_reference(s), (host, board))
            with patch.object(sdk.time, "monotonic_ns", return_value=host + 5_000_000_000):
                with self.assertRaisesRegex(RuntimeError, "IMU"):
                    sdk._imu_clock_reference(s)
