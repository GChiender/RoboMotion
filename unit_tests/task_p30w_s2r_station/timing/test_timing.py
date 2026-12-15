import unittest
import numpy as np
from s2r_station.timing_math import MS, pulses, response, bounds, mix

class Timing(unittest.TestCase):
    def test_repeated_edge(self):
        u = np.array([[0,0,0],[0,1,0],[-.2,1,0],[0,0,0],[.5,0,0],[0,0,0]])
        self.assertEqual(pulses(u), [(1,3),(4,5)])
        self.assertEqual(mix(u), 1)
        self.assertEqual(mix(u[[1,4]]), 0)

    def test_unobserved_boundary(self):
        self.assertEqual(pulses(np.array([[1,0,0],[0,0,0],[0,1,0]])), [(0,1),(2,3)])

    def test_interval_difference(self):
        self.assertEqual(bounds(10*MS,70*MS,50*MS,90*MS), (-20,80))

    def sample(self, t, y, settle=False):
        return response(t*MS,y,40*MS,600*MS,4*MS,settle)

    def test_three_confirmed_samples(self):
        t=np.arange(0,601,2)
        y=np.where((t==42)|(t>=48),.1,.05)
        r=self.sample(t,y)
        self.assertEqual((r['lo_ms'],r['hi_ms'],r['confirm_ms']), (6,8,12))

    def test_censor_gap(self):
        t=np.r_[np.arange(0,42,2),np.arange(48,601,2)]
        self.assertEqual(self.sample(t,np.where(t>=48,.2,0.))['status'],'board_gap')

    def test_already_moving(self):
        t=np.arange(0,601,2)
        self.assertEqual(self.sample(t,np.full(len(t),.06))['status'],'active_baseline')

    def test_stop_held(self):
        t=np.arange(0,601,2)
        y=np.where((t<50)|(t==64),.2,.05)
        r=self.sample(t,y,True)
        self.assertEqual((r['lo_ms'],r['hi_ms'],r['confirm_ms']), (24,26,526))


class Pairing(unittest.TestCase):
    def test_ack_before_later_shutdown(self):
        from s2r_station.timing_math import transition
        pair=transition(np.array([0,5,20]),1,2,100,np.array([0,8,28,91]),np.array([5,3,5,2]))
        self.assertEqual(pair, ('paired',1,2))

    def test_no_future_pad(self):
        from s2r_station.timing_math import nearest_prior
        z=nearest_prior(np.array([5,10,59,65,120]),np.array([10,60]),50)
        self.assertEqual(z.tolist(),[-1,0,0,1,-1])

    def test_next_request_censors_stop(self):
        from s2r_station.timing_math import transition
        pair=transition(np.array([0,5,20]),1,2,28,np.array([0,8,28]),np.array([5,3,5]))
        self.assertEqual(pair[0], 'exit_unresolved')


class PreMode(unittest.TestCase):
    def test_damping_does_not_define_first_leg_motion(self):
        from s2r_station.timing_math import earlier_leg
        t=np.arange(0,801,2)*MS
        y=np.zeros((len(t),16,7))
        y[t>=560*MS,0,0]=.021
        y[t>=550*MS,3,0]=.8
        y[t==520*MS,0,0]=.07
        r=earlier_leg(t,y,500*MS,780*MS)
        self.assertEqual((r['leg_lo_ms'],r['leg_hi_ms']), (58,60))
        self.assertEqual(r['leg_pre_peak_rad'],.07)

    def test_reject_negative_control(self):
        from s2r_station.timing_math import earlier_leg
        t=np.arange(0,801,2)*MS
        y=np.zeros((len(t),16,7))
        y[t<450*MS,1,0]=.05
        self.assertEqual(earlier_leg(t,y,500*MS,780*MS)['leg_status'],'active_baseline')


class OriginalCase(unittest.TestCase):
    def test_board_alignment(self):
        from s2r_station.timing_source import read_d, check
        from s2r_station.timing_audit import hand, frame_counts, episodes
        name, streams, cams, _ = read_d({})
        check(streams)
        pad, coverage = hand(streams)
        self.assertEqual((coverage['covered'],len(pad)),(7663,52))
        self.assertTrue(all(r['sample_lo_ms'] < 0 < r['sample_hi_ms'] for r in pad.values()))
        self.assertEqual(sum(r['three_board'] for r in frame_counts(name,streams,cams)),10600)
        events, modes, feedback = episodes(name, streams, pad)
        self.assertEqual((len(events),len(modes),sum(r['pairing']=='paired' for r in events)),(10,15,6))
        self.assertEqual(len(feedback),246)

    def test_lateral_order(self):
        import csv
        from pathlib import Path
        root=Path(__file__).resolve().parent/'正式'
        def read(key):
            with (root/(key+'.csv')).open(encoding='utf-8-sig') as f:
                return list(csv.DictReader(f))
        records=[r for r in read('片段') if '横移' in r['clip']]
        pure={r['clip'] for r in records if r['status']=='exported' and r['x_nonzero']==r['yaw_nonzero']=='0'}
        self.assertEqual(pure,{'左横移_003','左横移_005','右横移_001','右横移_002'})
        self.assertEqual(sum(int(r['xy_packets']) for r in records),128)
        for name in pure:
            pulse,=[r for r in read('脉冲') if r['clip']==name]
            self.assertEqual(pulse['leg_status'],'observed')
            self.assertEqual(float(pulse['pre_wheel_target_peak']),0.)
            hits=[r for r in read('响应') if r['clip']==name and r['edge']=='se2' and
                  r['channel'] in {'all16','wheels','gyro'}]
            self.assertEqual(len(hits),3)
            for r in hits:
                self.assertLess(float(pulse['leg_hi_ms']),float(r['lo_ms']))
                self.assertLess(int(r['confirm_ns']),int(pulse['enter_ns']))
                self.assertEqual(r['host_gap'],'0')
