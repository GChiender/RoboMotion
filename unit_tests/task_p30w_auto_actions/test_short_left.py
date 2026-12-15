"""Exercise the installed SDK serializer with a bytes-only, in-process sink."""
import contextlib
import io
import json
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_runner
from test_axis_control import Receiver, Clock, ZERO, drive
import auto_action_sdk

ACTION = '短时左横移'
LEFT = (0.0, .52, 0.0)


class ShortLeft(unittest.TestCase):
    def test_serialized_velocity(self):
        self._serialized(ACTION, 6)

    def test_two_second_sdk_packets(self):
        self._serialized("下探左横移2秒", 20)

    def _serialized(self, name, n):
        app = test_runner.load()
        with contextlib.redirect_stdout(io.StringIO()) as preview, \
                patch.object(app.CLIPS,'active_session',side_effect=AssertionError('device')):
            self.assertEqual(app.main(['--axis-plan']), 0)
        plan = json.loads(preview.getvalue())
        self.assertIn(name, plan)
        self.assertEqual(plan[name]['schedule'], dict(rate_hz=10, pre_s=2, move_s=n/10, post_s=2))
        self.assertEqual(plan["下探左横移"]["schedule"]["move_s"], 1.2)
        self.assertEqual(plan[name]["target"],plan["下探左横移"]["target"])
        Client, _ = auto_action_sdk.load_vendor()
        from latentos.codec import Se2VelocityCommandData
        packets = []
        sink = SimpleNamespace(velocity_cls=Se2VelocityCommandData,
                               velocity_publisher=SimpleNamespace(put=packets.append))
        class Local(Receiver):
            def send(self, *v):
                Client.send_velocity(sink, *v)
                super().send(*v)
        clock = Clock()
        ctrl = Local(clock)
        result = drive.execute(name, ctrl, lambda:None, lambda row:None, clock=clock)
        frames = [struct.unpack('<4sBBHQbqddd', p) for p in packets]
        self.assertTrue(all(r[:6]==(b'LOCD',1,0,0,0xa5a0714c5ad2f368,1) and r[6]>0 for r in frames))
        self.assertEqual([r[-3:] for r in frames], [ZERO]*20 + [LEFT]*n + [ZERO]*20)
        self.assertEqual(ctrl.calls[20+n][0]-ctrl.calls[20][0],n*100_000_000)
        self.assertEqual(result['send_count'],40+n)
        self.assertFalse(result['physical_stop_verified'])
        print(json.dumps(dict(move_s=n/10,transport='memory_only', frames=len(frames), nonzero_x=sum(r[-3]!=0 for r in frames),
                              left=sum(r[-2]==.52 for r in frames), nonzero_yaw=sum(r[-1]!=0 for r in frames))))

    def test_interleaved_forward_or_reverse(self):
        for tick in (10, 21, 26, 28, 46):
            for x in (-.15, .15):
                def alter(ctrl, rows):
                    if len(ctrl.calls) == tick:
                        rows[2] = (rows[2][0],x,*rows[2][2:])
                with self.subTest(tick=tick,x=x):
                    clock = Clock()
                    ctrl = Receiver(clock, alter)
                    events = []
                    with self.assertRaisesRegex(RuntimeError,'串轴'):
                        drive.execute(ACTION,ctrl,lambda:None,events.append,clock=clock)
                    self.assertEqual([v for _,v in ctrl.calls[tick:]], [ZERO]*6)
                    self.assertEqual([r['x'] for r in events if r['event']=='axis_conflict'], [x])

    def test_site_and_duration(self):
        app = test_runner.load()
        with patch.object(app.sys.stdin,'isatty',return_value=True), \
                patch('builtins.input',side_effect=['1']),contextlib.redirect_stdout(io.StringIO()) as preview:
            with self.assertRaisesRegex(ValueError, '净空'):
                app.confirm_axis_site(ACTION)
        self.assertIn('0.6 秒',preview.getvalue())
