import unittest

from s2r_scenecam import view


class TestPair(unittest.TestCase):
    def test_do_not_join_different_ticks(self):
        with self.assertRaisesRegex(ValueError, 'time'):
            view.pair_time(200, 300)

    def test_exact_exposure_offset(self):
        self.assertEqual(view.pair_time(0, -4), (0, -4))
        self.assertEqual(view.pair_time(100, 96), (100, 96))
        for bad in [(100, 100), (-100, -104), (201,197)]:
            with self.assertRaises(ValueError):
                view.pair_time(*bad)

    def test_unavailable_at_command(self):
        self.assertFalse(view.available(105.1, 100))
        self.assertTrue(view.available(120, 120))
        self.assertIsNone(view.available(None, 120))

    def test_old_reference_is_byte_identical(self):
        import base64
        from io import BytesIO
        from PIL import Image
        im = Image.open(BytesIO(base64.b64decode(view.previous()['image'])))
        self.assertEqual(im.size, (96, 54))
        self.assertTrue(view.matches_previous(im))
        im.putpixel((0, 1), (115, 128, 143))
        self.assertFalse(view.matches_previous(im))

    def test_relative_pose_in_start_frame(self):
        from math import pi
        x, y, yaw = view.relative((1, 4, pi/2), (3, 7, -pi))
        self.assertAlmostEqual(x, 3)
        self.assertAlmostEqual(y, -2)
        self.assertAlmostEqual(yaw, pi/2)
        self.assertIsNone(view.relative(None, (1, 4, 0)))

    def test_unsafe_html_text(self):
        self.assertNotIn('<', view.embed({'label': '</script>'}))


class TestData(unittest.TestCase):
    def setUp(self):
        blank = view.previous()['image']
        self.frame = dict(t=0, x=1.8, y=5.6, yaw=0., front=blank, rear=blank,
                          ready=98.1, permit=0, cmd=[0,0,0], speed=0, flags=[0,0])
        self.item = dict(site='W101', test='空场', reason='complete', complete=1,
                         end_ms=100, trace='a'*64, signed=2, steps=2, pairs=2,
                         change=[0., 0.], alerts=[0, 0], path=[[1.8,5.6],[1.8,5.6]],
                         frames=[self.frame,dict(self.frame, t=100, ready=185.9, permit=None, cmd=None)])
        self.map = dict(label='案例', family='车间', size=[17.2, 11.2], boxes=[],
                        start=[1.8,5.6], points=[[4,6]])
        self.data = dict(maps={'W101':self.map}, runs=[self.item])

    def read(self):
        return view.prepare(self.data)

    def test_partial_task_coverage(self):
        db=self.read()
        self.assertEqual(list(db['sites']['W101']['runs']), ['空场'])
        self.assertEqual(len(db['images']), 1)
        t=db['sites']['W101']['runs']['空场']
        self.assertEqual(t['frames'][0]['exposure'], (0, -4))
        self.assertFalse(t['frames'][0]['available'])
        self.assertIsNone(t['frames'][1]['permit'])
        self.assertIsNone(t['frames'][1]['cmd'])

    def test_duplicate_trial(self):
        self.data['runs'].append(self.item)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.read()

    def test_no_source_sha(self):
        self.item['trace']='xyz'
        with self.assertRaisesRegex(ValueError, 'trace'):
            self.read()

    def test_path_nan(self):
        self.item['path'][0][0]=float('nan')
        with self.assertRaisesRegex(ValueError, 'path'):
            self.read()

    def test_bad_flag(self):
        self.frame['flags']=[0,3]
        with self.assertRaisesRegex(ValueError, 'flags'):
            self.read()

    def test_broken_png(self):
        self.frame['rear']='eA=='
        with self.assertRaisesRegex(ValueError, 'PNG'):
            self.read()

    def test_duplicate_time(self):
        self.item['frames'][1]['t']=0
        with self.assertRaisesRegex(ValueError, 'time'):
            self.read()

    def test_change_in_range(self):
        self.item['change']=[0.3,1.1]
        with self.assertRaisesRegex(ValueError, 'change'):
            self.read()

    def test_no_later_cmd_on_earlier_image(self):
        self.frame['ready']= -10
        with self.assertRaisesRegex(ValueError, 'ready'):
            self.read()

    def test_terminal_classification(self):
        self.item.update(complete=0, reason='hold_timeout')
        self.assertEqual(self.read()['sites']['W101']['runs']['空场']['complete'], 0)

    def test_signed_and_complete(self):
        self.item.update(signed=1)
        with self.assertRaisesRegex(ValueError, 'signed'):
            self.read()

    def test_no_old_rear_event(self):
        self.item.update(test='后向', old_change=[0., 0.])
        with self.assertRaisesRegex(ValueError, 'rear baseline'):
            self.read()

    def test_missing_and_zero_differ(self):
        self.item.update(old_change=[0., 0.])
        t=self.read()['sites']['W101']['runs']['空场']
        self.assertIsNone(t['tail_change'])
        self.assertEqual(t['old_change'], [0., 0.])

    def test_seen_slot_was_ready(self):
        self.frame.update(ready=101.)
        self.item['frames'][1].update(seen_t=0,seen_flags=[0,0])
        with self.assertRaisesRegex(ValueError, 'not ready'):
            self.read()

    def test_seen_flags_are_from_older_slot(self):
        self.item['frames'][1].update(seen_t=0,seen_flags=[0,0],flags=[0,2])
        f=self.read()['sites']['W101']['runs']['空场']['frames'][1]
        self.assertEqual(f['flags'], [0,2])
        self.assertEqual(f['seen_flags'], [0,0])

    def test_future_frame(self):
        self.frame.update(seen_t=100,seen_flags=[0,0])
        with self.assertRaisesRegex(ValueError, 'future'):
            self.read()

    def test_invalid_counts_are_not_alerts(self):
        self.item.update(invalid=[1, 0])
        self.frame.update(flags=[2, 0])
        t=self.read()['sites']['W101']['runs']['空场']
        self.assertEqual(t['invalid'], [1,0])
        self.assertEqual(t['alerts'], [0,0])

    def test_mismatched_readout(self):
        self.item['frames'][1].update(seen_t=0, seen_flags=[0,1])
        with self.assertRaisesRegex(ValueError, 'older flags'):
            self.read()

    def test_render_without_scene_or_device(self):
        from pathlib import Path
        from hashlib import sha256
        from tempfile import TemporaryDirectory
        import json
        with TemporaryDirectory(dir=Path(__file__).parent) as scratch:
            file=Path(scratch)/'看板.json'
            self.map['label']='场景</script><video>'
            file.write_text(json.dumps(self.data))
            page=view.render(scratch)
            self.assertIn(sha256(file.read_bytes()).hexdigest(),page)
            self.assertNotIn('__DATA__', page)
            self.assertNotIn('<video>', page)
            self.assertNotIn('src="http', page)
            self.assertEqual(view.render(scratch),page)
