"""Exercise the field launcher without a robot or SSH connection."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / "步控只读采集.sh"


class FieldLauncher(unittest.TestCase):
    def setUp(self):
        self.assertTrue(LAUNCHER.is_file(), "缺少步控只读采集入口")
        self.assertTrue(os.access(LAUNCHER, os.X_OK), "现场入口须能直接执行")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        tools = self.root / "工具 目录"
        tools.mkdir()
        self.entry = Path(shutil.copy2(LAUNCHER, tools))
        native = tools / "motion"
        native.write_text(
            "#!/usr/bin/python3\n"
            "import json, os, sys\n"
            "with open(os.environ['CALLS'], 'a') as f:\n"
            "    f.write(json.dumps([os.getpid(), sys.argv[1:]]) + '\\n')\n"
            "sys.exit(int(os.environ.get('DOCTOR_STATUS', '0')) if sys.argv[1] == 'doctor' else 0)\n"
        )
        native.chmod(0o700)
        self.log = self.root / "calls.jsonl"
        self.env = dict(os.environ, HOME=str(self.root), CALLS=str(self.log))

    def launch(self, *args):
        with subprocess.Popen([str(self.entry), *args], cwd=self.root, env=self.env,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            stdout, stderr = proc.communicate(timeout=5)
            return proc.returncode, stdout + stderr, proc.pid

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_default_records_new_siblings_and_replaces_launcher_process(self):
        directories = []
        for _ in range(2):
            if self.log.exists():
                self.log.unlink()
            status, output, pid = self.launch()
            self.assertEqual(status, 0, output)
            doctor, record = self.calls()
            self.assertEqual(doctor[1], ["doctor"])
            self.assertEqual(record[0], pid)
            verb, directory = record[1]
            self.assertEqual(verb, "record")
            directory = Path(directory)
            self.assertEqual(directory.parent, self.root / "Workspace/RoboDog/实验/P30W_运动采集")
            self.assertRegex(directory.name, r"\d{8}T\d{6}")
            directories.append(directory)
        self.assertNotEqual(*directories)

    def test_profile_path_keeps_spaces_and_caller_working_directory(self):
        profile = "冻结 参数/profiles.json"
        (self.root / profile).parent.mkdir()
        (self.root / profile).touch()
        status, output, _ = self.launch("--profile", profile)
        self.assertEqual(status, 0, output)
        args = self.calls()[1][1]
        self.assertEqual(args[2], "--profile")
        self.assertEqual((self.root / args[3]).resolve(), self.root / profile)

    def test_failed_preflight_prevents_recording(self):
        self.env["DOCTOR_STATUS"] = "42"
        status, _, _ = self.launch()
        self.assertEqual(status, 42)
        self.assertEqual([args for _, args in self.calls()], [["doctor"]])

    def test_help_and_invalid_arguments_do_not_start_recording(self):
        for args, success in [(("--help",), True), (("--profile",), False), (("oops",), False)]:
            with self.subTest(args=args):
                status, output, _ = self.launch(*args)
                self.assertEqual(status == 0, success)
                self.assertIn("--profile", output)
                self.assertFalse(self.log.exists())
