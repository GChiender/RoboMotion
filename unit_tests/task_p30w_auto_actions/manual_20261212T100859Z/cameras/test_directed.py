import unittest
import directed as d


class TestDirected(unittest.TestCase):
    def test_D1_bracket(self):
        t = [5, 10, 15]
        self.assertEqual(d.bracket(t, 6), (0, 1))
        self.assertEqual(d.bracket(t, 5), (0, 0))
        self.assertEqual(d.bracket(t, 15), (2, 2))
        self.assertEqual(d.bracket(t, 4), (None, 0))
        self.assertEqual(d.bracket(t, 20), (2, None))

    def test_D2_status(self):
        ms = d.MS
        cases = [
            (10*ms, 20*ms, 1, False, 'matched', 0),
            (10*ms+1, 20*ms, 1, False, 'board_gap', None),
            (5*ms, 20*ms+1, 1, False, 'matched_host_jitter', 0),
            (5*ms, 20*ms, 2, False, 'sequence_gap', None),
            (5*ms, 20*ms, 1, True, 'frozen', None),
            (0, 0, 0, False, 'matched', 0),
        ]
        for dt, host, seq, frozen, status, ix in cases:
            self.assertEqual(d.select(dt//2, 0, dt, dt, host, seq, frozen), (status, ix))
        self.assertEqual(d.select(4, 0, 5, 5, 5, 1, False), ('matched', 1))

    def test_D3_windows(self):
        w = [('right', 5, 10), ('left', 10, 15)]
        self.assertEqual(d.classify_windows(10, w), ['left'])
        self.assertEqual(d.classify_windows(9, w), ['right'])
        self.assertEqual(d.classify_windows(15, w), [])

    def test_D4_address_and_loss(self):
        f = dict(camera='video0', camera_epoch=1, sequence=42, mjpg_file='video0/1.mjpg', offset_bytes=11,
                 length_bytes=12, board_unix_ns=9*d.MS, board_match_status='imu_gap',
                 board_nearest_imu_ns=None, transport=1, v4l2_flags=0x2000,
                 clock_uncertainty_ns=2000, host_rx_mono_ns=17*d.MS)
        t = [5*d.MS,10*d.MS]
        rows = [('1.gz',52,12*d.MS,5), ('2.gz',3,17*d.MS,6)]
        ok = d.make_pair(f,t,rows,set())
        self.assertEqual([ok[k] for k in ['left_shard','right_line','nearest_shard','nearest_line','imu_minus_frame_ns']], ['1.gz',3,'2.gz',3,d.MS])
        self.assertEqual(d.make_pair(f,t,rows,{0})['nearest_line'], None)
        f['board_unix_ns'] = 3*d.MS
        self.assertEqual(d.make_pair(f,t,rows,set())['status'], 'outside_direct')

    def test_D5_stopped_three_topic(self):
        import tempfile, json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)/'定向遥测实录'
            (p/'raw').mkdir(parents=True)
            (p/'raw/000001.jsonl.gz').touch()
            conf=dict(state='incomplete',reason='owner_or_operator_stop',closed_segments=1,
                      stop_mono_ns=100,queue_loss_by_topic={},missing_topics=['latentos/mc/se2_velocity_command'],
                      frames={'latentos/imu':10,'latentos/joint_state':20,'latentos/joint_command_mit':20,'latentos/mc/se2_velocity_command':0})
            (p/'capture.json').write_text(json.dumps(conf))
            try:
                success = len(d.sealed(p)[1])==1
            except ValueError:
                success = False
            self.assertTrue(success)
            conf.update(missing_topics=['latentos/imu'])
            (p/'capture.json').write_text(json.dumps(conf))
            with self.assertRaises(ValueError):
                d.sealed(p)
