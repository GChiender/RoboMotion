"""Native-clock eligibility. Only use synthetic arrays here."""
import json
import unittest

import numpy as np

from test_replay_group import group, MS, ORIGIN
from screen import inspect_groups, iter_epochs, slice_group


def packet():
    w, marks = group()
    w['dq'][:] = 0
    return w, marks


def repeat(w, shift=12000, reset=False):
    """Two 8s actions a given number of ms apart, receipt clock never resets."""
    both = {}
    for k, x in w.items():
        if k in ('joint_names','target_fields','imu_fields'):
            both[k] = x
            continue
        cut = shift // (5 if k.startswith('raw_imu') else 2)
        offset = shift*MS if k.endswith(('mono_ns','order')) or (
            not reset and k.endswith('send_ns')) else 0
        both[k] = np.concatenate((x[:cut], x+offset))
    both['raw_target'][:,:,6] = np.arange(len(both['send_ns']))[:,None] % 200
    return both


def screen(w, *events, known=True):
    result = inspect_groups(w, dict(intervals_known=known, intervals=list(events)))
    json.dumps(result, allow_nan=False)
    return result


class Groups(unittest.TestCase):
    def setUp(self):
        self.w, self.marks = packet()

    def row(self):
        return screen(self.w)['groups'][0]

    def test_exact_boundary_and_native_slicing(self):
        row = self.row()
        self.assertEqual(row['issues'], [])
        self.assertEqual(row['marks'], self.marks)
        self.assertTrue(row['eligible'])
        self.assertEqual(row['quiet_ns'], 5000*MS)
        sub = slice_group(self.w,row)
        self.assertEqual(sub['send_ns'][0], ORIGIN-2000*MS)
        self.assertEqual(sub['send_ns'][-1], ORIGIN+9998*MS)
        self.assertEqual(sub['raw_imu'].shape, (2400,10))

    def test_command_plateau_just_short(self):
        self.w['raw_target'][1800,1,0] += .01
        self.assertIn('hold_short', self.row()['issues'])

    def test_measured_motion_despite_static_targets(self):
        for k, j in [('dq', 15), ('dq', 0), ('raw_imu', 4)]:
            self.w,_=packet()
            self.w[k][len(self.w[k])//2, j] = .1
            self.assertIn('quiet_short', self.row()['issues'])

    def test_partial_and_missing_release(self):
        self.w['raw_target'][1050,1,3]=0
        self.assertIn('partial stiffness transition',self.row()['issues'])
        self.w,_=packet()
        self.w['raw_target'][5050:,:,3] = self.w['raw_target'][5000,:,3]
        self.assertIn('missing release', self.row()['issues'])

    def test_drive_during_rise_and_damping(self):
        for i,j,field,code in [(5200,1,4,'post_drive'), (200,0,1,'pre_drive'),
                               (1900,3,3,'unexpected_drive'), (1900,0,2,'unexpected_drive')]:
            self.w,_=packet()
            self.w['raw_target'][i,j,field] += .1
            self.assertIn(code, self.row()['issues'])

    def test_frozen_or_wrong_quaternion_and_bad_status(self):
        self.w['raw_imu'][100:121]=self.w['raw_imu'][100]
        self.w['raw_imu'][140,9]=.5
        self.w['err_num'][200,15]=2
        self.w['raw_target'][5200,:,6]=17
        self.assertTrue({'imu_invalid','quat_invalid','bad_status','mit_sequence'} <= set(self.row()['issues']))

    def test_short_edge_coverage(self):
        for name in ['raw_imu','raw_imu_mono_ns','raw_imu_order','raw_imu_send_ns']:
            self.w[name]=self.w[name][30:-30]
        self.assertIn('coverage_imu',self.row()['issues'])

    def test_gap_inside_outside(self):
        self.w['raw_imu_send_ns'] = self.w['raw_imu_send_ns'].copy()
        self.w['raw_imu_send_ns'][1200:] += 10*MS
        # Test host gaps separately, keeping packet order intact.
        res=screen(self.w)
        self.assertEqual(len(res['gaps']),1)
        self.assertIn('gap_imu',res['groups'][0]['issues'])
        self.w,_=packet()
        for k in ('mono_ns','raw_imu_mono_ns','raw_target_mono_ns'):
            self.w[k][self.w[k] >= ORIGIN-2050*MS]+=21*MS
        res=screen(self.w)
        self.assertEqual(len(res['gaps']),3)
        self.assertTrue(res['groups'][0]['eligible'])

    def test_events_optional_and_unknown(self):
        event=dict(kind='queue_loss',topic='latentos/imu',start_mono_ns=ORIGIN,end_mono_ns=None)
        self.assertIn('capture_event',screen(self.w,event)['groups'][0]['issues'])
        event['topic']='latentos/mc/se2_velocity_command'
        self.assertTrue(screen(self.w,event)['groups'][0]['eligible'])
        self.assertFalse(screen(self.w,known=False)['groups'][0]['eligible'])

    def test_no_double_count(self):
        res = screen(repeat(self.w,11000))
        self.assertEqual([r['eligible'] for r in res['groups']], [True,False])
        self.assertIn('overlap',res['groups'][1]['issues'])
        self.assertEqual(screen(repeat(self.w))['eligible'], 2)

    def test_clock_reset_no_crossing(self):
        w=repeat(self.w,reset=True)
        r=screen(w)
        self.assertTrue(r['resets'])
        self.assertEqual([g['marks'] for g in r['groups']], [self.marks]*2)
        self.assertFalse(r['groups'][0]['eligible'])
        self.assertTrue(r['groups'][1]['eligible'])
        self.assertGreaterEqual(len(list(iter_epochs(w))), 2)

    def test_wrong_schema_duplicate_or_reversed_receipt(self):
        for k in ['joint_names','state_order','mono_ns']:
            self.w,_=packet()
            self.w[k]=np.array(self.w[k])
            self.w[k][1]=self.w[k][0] if k!='mono_ns' else self.w[k][0]-1
            with self.assertRaises(ValueError):
                screen(self.w)

    def test_late_gyro_cannot_prove_five_seconds(self):
        # Target hold is exactly 5 s, gyro samples are staggered by 1 ms.
        for k in ('raw_imu_send_ns','raw_imu_mono_ns','raw_imu_order'):
            self.w[k] = self.w[k].copy()+MS
        self.w['raw_imu'][719,3] = .5
        row=self.row()
        self.assertIn('quiet_short',row['issues'])
        self.assertEqual(row['quiet_ns'],4995*MS)

    def test_unobserved_end_of_static_hold(self):
        self.w['dq'][4300,3]=.2
        row=self.row()
        self.assertEqual(row['quiet_ns'],4998*MS)
        self.assertFalse(row['eligible'])
