"""SR10-R5. Known per-axis values and conservative delay intervals."""
import csv
from pathlib import Path
import tempfile
import unittest

from imu_joint_tables import export_tables

ROOT = Path(__file__).resolve().parents[1]
JOINTS = [f'{leg}_{part}_joint' for leg in ('FL', 'RL', 'FR', 'RR')
          for part in ('hip', 'thigh', 'calf', 'foot')]


def example():
    phase = dict(start_ns=0, stop_ns=2_000_000, n_state=3, n_imu=2,
                 leg_rad=list(range(12)), wheel_rad_s=list(range(100, 104)),
                 gyro_rad_s=[.01, .02, .03], roll_rmse_deg=.4, pitch_rmse_deg=.5,
                 yaw_rmse_deg=.6, tilt_rmse_deg=.7, gravity_rmse_deg=.8,
                 tilt_peak_error_deg=2., tilt_peak_error_ns=1_000_000)
    missing = dict(status='no_quiet_edge')
    rows = [dict(joint=k, command_ns=None, real=missing, sim=missing, pair=None) for k in JOINTS]
    r = dict(status='estimated', channel='dq', delay_ms=10., interval_ms=[8., 10.])
    s = dict(r, delay_ms=6., interval_ms=[4., 6.])
    rows[0].update(command_ns=1_800_000_000_000_000_001, real=r, sim=s,
                   pair=dict(real_minus_sim_ms=4., bracket_ms=[2., 6.],
                             sample_within_4ms=True, interval_within_4ms=False))
    rows[1].update(real=r, sim=dict(s, channel='q'))
    rows[2].update(real=r, sim=s)
    model = dict(phases=dict.fromkeys(('rise','hold','sit','release','late','remaining'), phase),
                 edges=dict.fromkeys(('rise','sit','release'), dict(joints=rows[::-1])))
    return dict(models={'sr8': model, 'ref_j': model})


class Tables(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / 'evidence')
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def rows(self, name):
        self.assertTrue((self.out / name).is_file(), name)
        with (self.out / name).open(encoding='utf-8-sig', newline='') as f:
            table = csv.DictReader(f)
            self.assertIn('试次', table.fieldnames)
            return list(table)

    def test_headers_without_groups(self):
        export_tables(self.out, [], 'historical')
        self.assertEqual(self.rows('分阶段误差.csv'), [])
        self.assertEqual(self.rows('逐轴时延.csv'), [])

    def test_axis_mapping_and_pair_bounds(self):
        export_tables(self.out, [(3, example())], 'exercise')
        rows = self.rows('分阶段误差.csv')
        self.assertEqual(len(rows), 2 * 6 * 24)
        self.assertEqual({r['试次'] for r in rows}, {'3'})
        self.assertEqual({r['类别'] for r in rows}, {'合成演练'})
        sample = {r['通道']: r for r in rows if r['模型'] == 'sr8' and r['阶段'] == 'rise'}
        self.assertEqual(float(sample['FR_hip_joint']['RMSE']), 6.)
        self.assertEqual(sample['RR_foot_joint']['单位'], 'rad/s')
        self.assertEqual(float(sample['RR_foot_joint']['RMSE']), 103.)
        self.assertEqual(sample['IMU_角速度_z']['样本数'], '2')
        self.assertEqual(float(sample['IMU_倾角']['峰值时刻_ms']), 1.)
        edges = self.rows('逐轴时延.csv')
        self.assertEqual(len(edges), 2 * 3 * 16)
        e = {r['关节']: r for r in edges if r['模型'] == 'ref_j' and r['阶段'] == 'sit'}
        self.assertEqual(set(e), set(JOINTS))
        self.assertEqual(e[JOINTS[0]]['指令板时_ns'], '1800000000000000001')
        self.assertEqual(e[JOINTS[0]]['样本4ms初筛'], '通过')
        self.assertEqual(e[JOINTS[0]]['区间4ms初筛'], '未通过')
        self.assertEqual(float(e[JOINTS[0]]['差值上界_ms']), 6.)
        self.assertIn('通道', e[JOINTS[1]]['未验证原因'])
        self.assertIn('方向', e[JOINTS[2]]['未验证原因'])
        self.assertEqual(e[JOINTS[3]]['区间4ms初筛'], '未验证')
        self.assertEqual(e[JOINTS[3]]['实测时延_ms'], '')
        self.assertIn('no_quiet_edge', e[JOINTS[3]]['未验证原因'])

    def test_invalid_mode_and_reuse(self):
        with self.assertRaises(ValueError):
            export_tables(self.out, [], 'validation')
        export_tables(self.out, [], 'calibration')
        with self.assertRaises(FileExistsError):
            export_tables(self.out, [], 'exercise')
