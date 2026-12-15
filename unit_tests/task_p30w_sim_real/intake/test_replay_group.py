"""SR10 offline replay. Never open a recording or a device."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import replay_group as replay

HERE = Path(__file__).resolve().parent
SOURCE = ((Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集')
          / '步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01')
# Published SR9 supplementary model digests, independent of the code under test.
EXPECTED = {
    'sr8': 'bf9d2f9b870695e2142b84a9122fc5d929e8bcccc063af95c41958909b0385e6',
    'ref_j': 'cb19fb066a0ffbc87ec77d17b93832c96510fe7311b60713ac4cf02beaf39410',
}
MS = 1_000_000
ORIGIN = 1_800_000_000_000_000_103


def group():
    # 500 Hz commands/feedback, 200 Hz IMU. A non-round epoch catches float timestamps.
    offset = np.arange(-2100, 10100, 2, dtype=np.int64)
    t = ORIGIN + offset * MS
    imu_t = ORIGIN + np.arange(-2100, 10100, 5, dtype=np.int64) * MS
    marks = [ORIGIN + k * MS for k in [0, 1500, 6500, 8000]]
    seated = np.tile([0., 3.1, -2.5, 0.], 4)
    stand = np.tile([0., .8, -1.5, 0.], 4)
    ratio = np.interp(offset, [0, 1500, 6498, 7998], [0., 1., 1., 0.])
    q = seated + ratio[:, None] * (stand - seated)
    cmd = np.zeros((len(t), 16, 7))
    cmd[:, :, 0] = q
    cmd[(offset >= 0) & (offset < 8000), :, 3] = np.tile([500., 500., 500., 0.], 4)
    cmd[:, :, 4] = np.tile([5., 5., 5., 2.], 4)
    cmd[:, :, 5] = 60.
    cmd[:, :, 6] = np.arange(len(t))[:, None] % 200
    imu = np.zeros((len(imu_t), 10))
    imu[:, 0] = np.sin(np.arange(len(imu_t))) * .001
    imu[:, 2] = 9.81
    imu[:, 9] = 1.
    w = dict(joint_names=replay.dyn.JOINTS, target_fields=replay.dyn.TARGET_FIELDS,
             imu_fields=replay.dyn.IMU_FIELDS, send_ns=t, mono_ns=t+2, state_order=t+2,
             raw_target_send_ns=t.copy(), raw_target_mono_ns=t+1, raw_target_order=t+1,
             raw_imu_send_ns=imu_t, raw_imu_mono_ns=imu_t.copy(), raw_imu_order=imu_t,
             q=q, dq=np.gradient(q, .002, axis=0), tau=np.zeros_like(q),
             state_num=np.full_like(q, 4096), err_num=np.zeros_like(q),
             raw_target=cmd, raw_imu=imu)
    return w, marks


class Replay(unittest.TestCase):
    def test_frozen_profiles(self):
        card = replay.model_card(SOURCE)
        self.assertIn('profiles', card)
        self.assertEqual({k: v['fingerprint'] for k, v in card['profiles'].items()}, EXPECTED)
        params = card['effective_parameters']
        self.assertEqual(len(params), 16)
        self.assertEqual([v['delay_ms'] for v in params.values()], [4, 0, 0, 0] * 4)
        self.assertEqual(card['step_ns'], 500000)
        self.assertEqual(json.loads(json.dumps(card, allow_nan=False)), card)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE.parent / 'evidence')
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'group'

    def test_same_control_no_reset_all_six_phases(self):
        w, marks = group()
        with patch.object(replay.dyn, 'simulate', wraps=replay.dyn.simulate) as run:
            result = replay.score_group(SOURCE, w, marks, self.out)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(result, json.loads((self.out / 'result.json').read_text()))
        self.assertEqual(result['marks'], marks)
        self.assertEqual(result['window']['t0_ns'], ORIGIN - 40*MS)
        self.assertEqual(result['window']['end_ns'], ORIGIN + 10000*MS - 1)
        t = w['raw_target_send_ns']
        for start, expected in [(-40, result['window']['command_sha256']),
                                (-44, result['history_sha256'])]:
            mask = (t >= ORIGIN + start*MS) & (t < ORIGIN + 10000*MS)
            self.assertEqual(hashlib.sha256(t[mask].tobytes() +
                             w['raw_target'][mask, :, :6].tobytes()).hexdigest(), expected)
        for call in run.call_args_list:
            self.assertEqual(call.args[1:3], (ORIGIN - 40*MS, ORIGIN + 10000*MS - 1))
            self.assertEqual(set(call.args[3]), {'q', 'dq', 'imu'})
            np.testing.assert_array_equal(call.args[4], t[mask])
            np.testing.assert_array_equal(call.args[5], w['raw_target'][mask, :, :6])
        for name, fingerprint in EXPECTED.items():
            row = result['models'][name]
            self.assertEqual(row['fingerprint'], fingerprint)
            self.assertEqual(set(row['edges']), {'rise', 'sit', 'release'})
            for edges in row['edges'].values():
                self.assertCountEqual([j['joint'] for j in edges['joints']], replay.dyn.JOINTS)
                for j in edges['joints']:
                    self.assertIn('pair', j)
                    if j['joint'].endswith('_foot_joint'):
                        self.assertIsNone(j['pair'])
            phases = row['phases']
            self.assertEqual(list(phases), ['rise', 'hold', 'sit', 'release', 'late', 'remaining'])
            self.assertEqual([m['n_state'] for m in phases.values()], [750,2500,750,150,450,400])
            self.assertEqual([m['n_imu'] for m in phases.values()], [300,1000,300,60,180,160])
            file = self.out / row['curves']
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), row['curves_sha256'])
            with np.load(file, allow_pickle=False) as v:
                np.testing.assert_array_equal(v['state_ns'], np.arange(0, 10000, 2) * MS)
                np.testing.assert_array_equal(v['imu_ns'], np.arange(0, 10000, 5) * MS)
                for k, field, n in [('q','leg_rad',12), ('wheel','wheel_rad_s',4),
                                    ('gyro','gyro_rad_s',3)]:
                    diff = v['sim_'+k] - v['real_'+k]
                    self.assertEqual(diff.shape[1], n)
                    t = v['imu_ns' if k == 'gyro' else 'state_ns']
                    err = np.sqrt(np.mean(diff[t >= 9200*MS]**2, axis=0))
                    np.testing.assert_allclose(phases['remaining'][field], err)

    def refuse(self, w, marks):
        with patch.object(replay.dyn, 'simulate', side_effect=AssertionError('integrated invalid input')):
            with self.assertRaises(ValueError):
                replay.score_group(SOURCE, w, marks, self.out)
        self.assertFalse(self.out.exists())

    def test_one_ns_phase_drift(self):
        w, marks = group()
        marks[1] += 1
        self.refuse(w, marks)

    def test_exact_standing_length(self):
        w, marks = group()
        marks[2] -= 2*MS
        w['raw_target'][w['raw_target_send_ns'] == marks[2], 1, 0] = .801
        self.refuse(w, marks)

    def test_pre_window_required(self):
        w, marks = group()
        for key in ('raw_imu', 'raw_imu_send_ns', 'raw_imu_mono_ns', 'raw_imu_order'):
            w[key] = w[key][100:]
        self.refuse(w, marks)

    def test_unchanged_damping_in_final_tail(self):
        w, marks = group()
        w['raw_target'][-60, 0, 4] += .01
        self.refuse(w, marks)

    def test_invalid_inputs(self):
        for kind in ('clock', 'heart', 'frozen', 'late', 'bad_order', 'joint_status'):
            w, marks = group()
            if kind == 'clock':
                w['raw_target_send_ns'][2001] -= 2*MS
            elif kind == 'heart':
                w['raw_target'][3000, 15, 6] = 50
            elif kind == 'frozen':
                w['raw_imu'][1000:1021, 0] = .1
            elif kind == 'late':
                for key in ('raw_imu', 'raw_imu_send_ns', 'raw_imu_mono_ns', 'raw_imu_order'):
                    w[key] = w[key][:-100]
            elif kind == 'bad_order':
                w['joint_names'] = w['joint_names'][::-1]
            else:
                w['err_num'][2100, 0] = 1
            with self.subTest(kind=kind):
                self.refuse(w, marks)

    def test_no_overwrite(self):
        self.out.mkdir()
        old = self.out / 'result.json'
        old.write_text('unchanged')
        with self.assertRaises(FileExistsError):
            replay.score_group(SOURCE, *group(), self.out)
        self.assertEqual(old.read_text(), 'unchanged')
