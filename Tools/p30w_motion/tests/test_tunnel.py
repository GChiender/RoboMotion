"""No remote connection. Verify that local forwarding can only follow successful identity checks."""

import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tunnel


class Forwarding(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        p = Path(temp.name)
        pin = p / "known_hosts"
        pin.touch()
        cfg = dict(
            hosts=["192.0.2.1"],
            host_key_alias="p30w-test",
            user="operator",
            interface="test0",
            device_name="P30W-test",
            known_hosts=str(pin),
        )
        self.tunnel = tunnel.Tunnel(cfg, p)
        self.addCleanup(self.tunnel.close)

    def verify(self, actual_name):
        child = MagicMock()
        child.expect.return_value = 0
        steps = []

        def open_master(binary, args, **kw):
            self.assertIn("-N", args)
            self.assertIn("StrictHostKeyChecking=yes", args)
            self.assertNotIn("-L", args)
            steps.append("master")
            return child

        def control(args, **kw):
            if args[-1] == "hostname":
                steps.append("identify")
                return SimpleNamespace(returncode=0, stdout=actual_name + "\n")
            self.assertIn("forward", args)
            self.assertIn(f"127.0.0.1:{self.tunnel.port}:127.0.0.1:7447", args)
            steps.append("forward")
            return SimpleNamespace(returncode=0)

        with (
            patch.object(tunnel.pexpect, "spawn", side_effect=open_master),
            patch.object(tunnel.subprocess, "run", side_effect=control),
        ):
            if actual_name == "P30W-test":
                self.assertTrue(self.tunnel.connect("192.0.2.1"))
            else:
                with self.assertRaises(tunnel.IdentityError):
                    self.tunnel.connect("192.0.2.1")
        return steps

    def test_pin_and_hostname_precede_forward(self):
        self.assertEqual(self.verify("P30W-test"), ["master", "identify", "forward"])

    def test_wrong_robot_never_forwards(self):
        self.assertEqual(self.verify("wrong"), ["master", "identify"])
