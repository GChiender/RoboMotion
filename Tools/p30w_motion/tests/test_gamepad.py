"""RoboTest joystick checks have no robot or OS input dependency."""
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

ENTRY = Path(__file__).resolve().parents[1] / "motion"


def axes(lx=0, ly=0, rx=0, ry=0, hx=0, hy=0):
    return dict(zip(("0", "1", "3", "4", "16", "17"), (lx, ly, rx, ry, hx, hy)))


def replay(frames, *, mode="off"):
    with tempfile.TemporaryDirectory() as root:
        trace = Path(root) / "trace.jsonl"
        trace.write_text("".join(json.dumps([i, v]) + "\n" for i, v in enumerate(frames)))
        return subprocess.run(
            [str(ENTRY), "gamepad", "--replay", str(trace), *(["--mode", mode] if mode else [])],
            capture_output=True, text=True, timeout=4,
        )


class StickLayout(unittest.TestCase):
    def test_six_directions_and_return(self):
        samples = [axes(), axes(ly=-32768), axes(ly=32767), axes(lx=-32768),
                   axes(lx=32767), axes(rx=-32768), axes(rx=32767), axes()]
        result = replay(samples)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([row['preview'] for row in rows], [
            [0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0],
            [0, -1, 0], [0, 0, 1], [0, 0, -1], [0, 0, 0],
        ])

    def test_hat_is_not_an_analog_stick(self):
        result = replay([axes(hx=1), axes(hy=-1), axes(ry=32767), axes()])
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([r["preview"] for r in rows], [[0, 0, 0]] * 4)
        self.assertEqual([r.get("hat_active") for r in rows], [True, True, False, False])

    def test_center_deadzone_and_combination(self):
        result = replay([axes(128, -129, -386, -129), axes(-1516, 1515, 0),
                         axes(1760, -1761, 1639), axes(-32768, -32768, 32767, -32768)])
        self.assertEqual(result.returncode, 0, result.stderr)
        vectors = [json.loads(line)["preview"] for line in result.stdout.splitlines()]
        self.assertEqual(vectors[:2], [[0, 0, 0], [0, 0, 0]])
        self.assertAlmostEqual(math.hypot(*vectors[-1][:2]), 1)
        self.assertEqual(vectors[-1][2], -1)
        self.assertTrue(0 < vectors[2][0] < 0.0001)
        self.assertTrue(-0.0001 < vectors[2][1] < 0)
        self.assertAlmostEqual(vectors[2][2], -1639/32767)

    def test_refuse_bad_samples(self):
        for sample in [axes(lx=32768), axes(ly=-32769), axes(hy=2), axes(ry=True),
                       axes(rx=0.1), {"0": 0, "1": 0, "3": 0}, []]:
            with self.subTest(frame=sample):
                result = replay([sample])
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("Traceback", result.stderr)

    def test_empty_is_not_a_pass(self):
        result = replay([])
        self.assertNotEqual(result.returncode, 0)

    def test_local_monitor_is_opt_in_and_mutually_exclusive(self):
        result = subprocess.run([str(ENTRY), 'gamepad', '--help'], capture_output=True,
                                text=True, timeout=4)
        self.assertIn('--local', result.stdout)
        for extra in [[], ['--replay', 'no-input', '--local']]:
            run = subprocess.run([str(ENTRY), 'gamepad', *extra], capture_output=True,
                                 text=True, timeout=4)
            self.assertEqual(run.returncode, 2)

    def test_invalid_device_overrides_are_not_applied(self):
        import shutil
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for filename in ('motion', 'gamepad.py'):
                shutil.copy(ENTRY.parent / filename, folder)
            profile = json.loads((ENTRY.parent / 'f710_ps5.json').read_text())
            profile["device"] = "0000:0000"
            (folder / 'f710_ps5.json').write_text(json.dumps(profile))
            trace = folder / 'trace'
            trace.write_text(json.dumps([1, axes(hy=1)]))
            out = subprocess.run([str(folder / 'motion'), 'gamepad', '--replay', str(trace)],
                                 text=True, capture_output=True, timeout=4)
            self.assertNotEqual(out.returncode, 0)
            self.assertNotIn('Traceback', out.stderr)
            self.assertIn('映射', out.stderr)

    def test_bad_timestamps_and_duplicate_axis(self):
        sample = json.dumps(axes())
        bad = [f'[-1, {sample}]\n[0, {sample}]', f'[12, {sample}]\n[11, {sample}]',
               '[0, {"0": 32767, ' + sample[1:] + ']']
        with tempfile.TemporaryDirectory() as root:
            trace = Path(root) / "bad"
            for line in bad:
                with self.subTest(line=line):
                    trace.write_text(line)
                    out = subprocess.run([str(ENTRY), 'gamepad', '--replay', str(trace)],
                                         text=True, capture_output=True, timeout=4)
                    self.assertNotEqual(out.returncode, 0)
                    self.assertNotIn("Traceback", out.stderr)


class Receiver(unittest.TestCase):
    def run_fake(self, packets, found=1):
        from unittest.mock import patch
        from Tools.p30w_motion import gamepad
        from contextlib import redirect_stdout
        import io
        profile = gamepad.load_profile()
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root:
            dummy = Path(root) / "receiver"
            dummy.touch()
            with patch.object(Path, "glob", return_value=[dummy] * found), \
                    patch.object(gamepad.fcntl, "ioctl", side_effect=packets), \
                    patch.object(gamepad.time, "monotonic", side_effect=[0, 0, 31]), \
                    patch.object(gamepad.time, "sleep"), redirect_stdout(output):
                gamepad.read_local(profile)
        return output.getvalue()

    def test_absent_ambiguous_and_wrong_id(self):
        for count in (0, 2):
            with self.assertRaises(ValueError):
                self.run_fake([], found=count)
        with self.assertRaises(ValueError):
            self.run_fake([bytes(8)])

    def test_bad_range_and_disconnect(self):
        import struct
        identity = struct.pack('HHHH', 3, 0x046d, 0xc21f, 1)
        with self.assertRaises(ValueError):
            self.run_fake([identity, bytes(24)])
        with self.assertRaises(OSError):
            self.run_fake([identity, OSError('unplugged')])

    def test_cached_sample_disclosed(self):
        import struct
        identity = struct.pack('HHHH', 3, 0x046d, 0xc21f, 1)
        sticks = [struct.pack('iiiiii', n, -32768, 32767, 0, 0, 0) for n in (0, -32768, 0, 0)]
        hat = struct.pack('iiiiii', 0, -1, 1, 0, 0, 0)
        output = self.run_fake([identity, *sticks, hat, struct.pack('iiiiii', 1, -1, 1, 0, 0, 0)])
        self.assertIn('前后 +1.000', output)
        self.assertIn('100.0%', output)
        self.assertIn('缓存', output)


class AnalogDefault(unittest.TestCase):
    def test_neutral_and_half_stroke_from_measured_limits(self):
        inputs = [axes(128, -129), axes(128, -16449), axes(128, 16319),
                  axes(-16320, -129), axes(16448, -129)]
        run = replay(inputs, mode=None)
        self.assertEqual(run.returncode, 0, run.stderr)
        rows = [json.loads(s) for s in run.stdout.splitlines()]
        for row, expected in zip(rows, [(0,0),(.5,0),(-.5,0),(0,.5),(0,-.5)]):
            for actual, target in zip(row["left_stick"], expected):
                self.assertAlmostEqual(actual, target, delta=.00002)
            self.assertAlmostEqual(row["translation_fraction"],
                                   9/19 if any(expected) else 0, delta=.00002)

    def test_invalid_calibration_is_rejected(self):
        from unittest.mock import patch
        from Tools.p30w_motion import gamepad
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "layout.json"
            config = json.loads(gamepad.PROFILE.read_text())
            for invalid in (None, {}, {"ABS_X": True, "ABS_Y": -129},
                            {"ABS_X": 128, "ABS_Y": 32767}):
                config["left_center"] = invalid
                path.write_text(json.dumps(config))
                with patch.object(gamepad, "PROFILE", path), self.assertRaises(ValueError):
                    gamepad.load_profile()

    def test_default_throttle_in_all_four_directions(self):
        for channel, index in (("ly", 0), ("lx", 1)):
            for sign in (-1, 1):
                with self.subTest(channel=channel, sign=sign):
                    center = -129 if channel == "ly" else 128
                    end = -32768 if sign < 0 else 32767
                    raw = [round(center + (end-center)*f) for f in (1, .75, .5, .25)]
                    points = [axes(**{channel: n}) for n in [*raw, center + sign*1631, center]]
                    result = replay(points, mode=None)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    rows = [json.loads(s) for s in result.stdout.splitlines()]
                    self.assertEqual({row["mode"] for row in rows}, {"off"})
                    self.assertEqual(len(rows), len(points))
                    expected = [1, 14/19, 9/19, 4/19, 0, 0]
                    for row, scale in zip(rows, expected):
                        self.assertAlmostEqual(row["preview"][index], -sign * scale, delta=0.00004)
                        self.assertAlmostEqual(row["translation_fraction"], scale, delta=0.00004)
                        self.assertEqual(row["preview"][1 - index], 0)
                        self.assertEqual(row["preview"][2], 0)

    def test_diagonal_and_turn_are_independent(self):
        run = replay([axes(-32768, -32768, -16384), axes(0, 0, -16384, hy=-1)], mode=None)
        self.assertEqual(run.returncode, 0, run.stderr)
        diagonal, turn = [json.loads(s) for s in run.stdout.splitlines()]
        self.assertAlmostEqual(diagonal["preview"][0], 1 / math.sqrt(2))
        self.assertAlmostEqual(diagonal["preview"][1], 1 / math.sqrt(2))
        self.assertAlmostEqual(diagonal["translation_fraction"], 1)
        self.assertEqual(diagonal["preview"][2], 0.5)
        self.assertEqual(turn["preview"], [0, 0, 0.5])
        self.assertEqual(turn["translation_fraction"], 0)
        self.assertTrue(turn["hat_active"])


class GreenMode(unittest.TestCase):
    def test_explicit_green_left_stick_and_right_yaw(self):
        points = [axes(hy=-1), axes(hy=1), axes(hx=-1), axes(hx=1),
                  axes(rx=-32768), axes(rx=32767), axes(ry=32767), axes()]
        result = replay(points, mode="green")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([r['preview'] for r in rows], [
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
            [0, 0, 1], [0, 0, -1], [0, 0, 0], [0, 0, 0],
        ])
        self.assertEqual({r['mode'] for r in rows}, {'green'})

    def test_unused_channel_never_leaks_or_changes_binding(self):
        points = [axes(lx=32767, ly=-32768), axes(hx=-1, hy=1, rx=-16384),
                  axes(ly=32767, hy=-1, rx=32767), axes()]
        r = replay(points, mode="green")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual([json.loads(l)['preview'] for l in r.stdout.splitlines()],
                         [[0, 0, 0], [-1, 1, 0.5], [1, 0, -1], [0, 0, 0]])

    def test_invalid_axis_override_is_rejected(self):
        from unittest.mock import patch
        from Tools.p30w_motion import gamepad
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "layout.json"
            config = json.loads(gamepad.PROFILE.read_text())
            config['axes']['yaw']['axis'] = 'ABS_HAT0X'
            f.write_text(json.dumps(config))
            with patch.object(gamepad, 'PROFILE', f), self.assertRaises(ValueError):
                gamepad.load_profile()
