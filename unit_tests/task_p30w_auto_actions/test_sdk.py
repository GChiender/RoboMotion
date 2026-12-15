"""Run with /usr/bin/python3. The SDK uses an in-process Zenoh transport double."""

import json
import sys
import subprocess
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

TOOLS = Path(__file__).resolve().parents[2] / "Tools/p30w_motion"
sys.path.insert(0, str(TOOLS))
import auto_action_sdk as sdk


class SdkTest(unittest.TestCase):
    def test_original_sdk_uses_only_candidate_and_decodes_actual_selected_topic(self):
        self.assertTrue(hasattr(sdk, "open_controller"), "missing original SDK adapter")
        sdk.load_vendor()
        import zenoh
        from latentos.codec import (
            Se2VelocityCommandData,
            WorkerThreadQueryRequest,
            WorkerThreadQueryReply,
        )

        network, sends = MagicMock(), []

        def publisher(topic, **qos):
            self.assertEqual(topic, "latentos/mc/cmd_candidate/sdk")
            handle = MagicMock()
            handle.put.side_effect = sends.append
            return handle

        network.declare_publisher.side_effect = publisher
        board_alive = [True]
        capture_alive = [True]
        network.is_closed.return_value = False
        network.info.transports.return_value = [object()]

        @contextmanager
        def trusted(_):
            def check(*, require_recorder=True):
                if require_recorder and not capture_alive[0]:
                    raise RuntimeError("recorder closed")
                if not board_alive[0]:
                    raise RuntimeError("tunnel closed")

            yield "127.0.0.1:32456", check

        def query(topic, callback, *, payload, **qos):
            self.assertEqual(topic, "latentos/main/mc/worker_query")
            request = WorkerThreadQueryRequest.decode(payload)
            self.assertEqual(request.executer_name, "motion_control")
            reply = WorkerThreadQueryReply()
            reply.fill_codec_metadata(1_000_000_000)
            reply.executer_name = "motion_control"
            reply.ok = True
            reply.result_code = reply.RC_OK
            reply.request_id = request.request_id
            reply.current_group = "locomotion"
            callback(SimpleNamespace(ok=SimpleNamespace(payload=reply.encode())))

        network.get.side_effect = query
        with (
            patch.object(sdk, "verified_endpoint", trusted),
            patch.object(zenoh, "open", return_value=network) as opener,
            sdk.open_controller(Path("/dummy")) as ctl,
        ):
            config = json.loads(str(opener.call_args.args[0]))
            self.assertEqual(config["connect"]["endpoints"], ["tcp/127.0.0.1:32456"])
            self.assertFalse(config["scouting"]["multicast"]["enabled"])
            self.assertFalse(config["scouting"]["gossip"]["enabled"])
            self.assertEqual(sends, [])
            with self.assertRaises(RuntimeError):
                ctl.send(0.1, 0, 0)
            ctl.check_locomotion()
            self.assertEqual(ctl.latest(), None)
            ctl.send(-0.1, 0.0, 0.0)
            self.assertEqual(len(sends), 1)
            topic, notify = network.declare_subscriber.call_args.args
            self.assertEqual(topic, "latentos/mc/se2_velocity_command")
            self.assertEqual(ctl.latest(), None)
            notify(SimpleNamespace(payload=sends[0]))
            seen = ctl.latest()
            self.assertGreater(seen[0], 0)
            self.assertEqual(seen[1:], (-0.1, 0.0, 0.0))
            notify(SimpleNamespace(payload=sends[0]))  # repeating a source timestamp cannot refresh it
            self.assertIsNone(ctl.latest())
            frame = Se2VelocityCommandData.decode(sends[0])
            frame.send_time_ns += 1
            frame.yaw = float("nan")
            notify(SimpleNamespace(payload=frame.encode()))
            self.assertIsNone(ctl.latest())
            capture_alive[0] = False
            with self.assertRaises(RuntimeError):
                ctl.send(-0.1, 0, 0)
            ctl.send(0.0, 0.0, 0.0)
            self.assertEqual(Se2VelocityCommandData.decode(sends[-1]).x, 0)
            self.assertEqual(len(sends), 2)
            network.info.transports.return_value = []
            with self.assertRaises(RuntimeError):
                ctl.send(0.0, 0.0, 0.0)
            network.info.transports.return_value = [object()]
            board_alive[0] = False
            with self.assertRaises(RuntimeError):
                ctl.send(0.1, 0, 0)
            with self.assertRaises(RuntimeError):
                ctl.send(0.0, 0.0, 0.0)
            self.assertEqual(len(sends), 2)
            opener.assert_called_once()
        network.close.assert_called_once()
        network.declare_subscriber.return_value.undeclare.assert_called_once()

    def test_locomotion_reply_must_match_request_and_be_settled(self):
        _, opts = sdk.load_vendor()
        client = MagicMock()
        ctl = sdk._Controller(client, opts, lambda **kw: None)
        for group, transitioning, correlates, ok in (
            ("stand", False, True, True),
            ("locomotion", True, True, True),
            ("locomotion", False, False, True),
            ("locomotion", False, True, False),
        ):

            def reply(opt):
                return SimpleNamespace(
                    ok=ok,
                    current_group=group,
                    is_transitioning=transitioning,
                    request_id=opt.request_id if correlates else "unrelated",
                )

            client.query_motion_control_state.side_effect = reply
            with self.assertRaises(RuntimeError):
                ctl.check_locomotion()
            with self.assertRaises(RuntimeError):
                ctl.send(0.1, 0, 0)
        client.send_velocity.assert_not_called()

    def test_ssh_requires_recording_station_pin_and_registered_peer(self):
        proc = MagicMock()
        proc.exe.return_value = "/usr/bin/ssh"
        cfg = {
            "host_key_alias": "robot-a",
            "user": "operator",
            "hosts": ["192.0.2.2"],
            "known_hosts": "/etc/example-known-hosts",
        }
        options = [
            "UserKnownHostsFile=/etc/example-known-hosts",
            "HostKeyAlias=robot-a",
            "StrictHostKeyChecking=yes",
            "HostKeyAlgorithms=ssh-ed25519",
            "GlobalKnownHostsFile=/dev/null",
        ]
        args = [
            "/usr/bin/ssh",
            "-M",
            "-N",
            *(item for opt in options for item in ("-o", opt)),
            "--",
            "operator@192.0.2.2",
        ]
        proc.cmdline.return_value = args
        self.assertTrue(sdk.pinned_ssh(proc, cfg))
        proc.cmdline.return_value = [*args[:-1], "operator@192.0.2.3"]
        self.assertFalse(sdk.pinned_ssh(proc, cfg))
        proc.cmdline.return_value = [arg for arg in args if arg != "StrictHostKeyChecking=yes"]
        self.assertFalse(sdk.pinned_ssh(proc, cfg))

    def test_real_pidfds_distinguish_writer_and_original_master(self):
        import psutil

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "session.json").write_text(
                json.dumps(
                    dict(
                        transport="pinned_ssh",
                        source_kind="real",
                        device=sdk.DEVICE,
                        boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    )
                )
            )
            station = root / "station.json"
            station.write_text(json.dumps(dict(device_name=sdk.DEVICE)))
            # The three real local processes provide pollable pidfds. Only discovery is faked.
            children = []
            try:
                for _ in range(3):
                    children.append(subprocess.Popen(["/bin/sleep", "10"]))
                launcher, recorder, ssh = children
                owner, writer, master = [MagicMock(pid=p.pid) for p in children]
                owner.children.return_value = [writer, master]
                writer.ppid.return_value = owner.pid
                writer.cmdline.return_value = [
                    "capture.py",
                    "--endpoint",
                    "127.0.0.1:32123",
                ]
                writer.connections.return_value = [
                    SimpleNamespace(status="ESTABLISHED", raddr=("127.0.0.1", 32123))
                ]
                writer.name.return_value = "capture"
                master.name.return_value = "ssh"
                master.connections.return_value = [
                    SimpleNamespace(status="LISTEN", laddr=("127.0.0.1", 32123))
                ]
                with (
                    patch.dict(os.environ, P30W_MOTION_CONFIG=str(station)),
                    patch.object(sdk, "lock_owner", side_effect=[owner.pid, writer.pid]),
                    patch.object(psutil, "Process", side_effect=[owner, writer]),
                    patch.object(sdk, "pinned_ssh", return_value=True),
                    sdk.verified_endpoint(root) as (_, check),
                ):
                    check()
                    recorder.terminate()
                    recorder.wait(timeout=1)
                    with self.assertRaises(RuntimeError):
                        check()
                    check(require_recorder=False)
                    ssh.terminate()
                    ssh.wait(timeout=1)
                    with self.assertRaises(RuntimeError):
                        check(require_recorder=False)
            finally:
                for child in children:
                    if child.poll() is None:
                        child.terminate()
                    child.wait(timeout=1)

    def test_reject_unverified_session_before_loading_any_sdk(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "session.json").write_text(
                json.dumps(
                    {
                        "source_kind": "real",
                        "device": "P30W-C0-HW0D3",
                        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                        "transport": "external_loopback",
                    }
                )
            )
            with (
                patch.object(sdk, "load_vendor") as load,
                self.assertRaises(RuntimeError),
            ):
                with sdk.open_controller(path):
                    self.fail("external loopback accepted")
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
