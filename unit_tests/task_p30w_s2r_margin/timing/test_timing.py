import unittest
from s2r_margin.timing import Gate,M


class Clock(unittest.TestCase):
    def test_missing(self):
        g=Gate()
        g.sample(3*M,0,0.)
        self.assertEqual(g.status(23*M+1),'imu_silent')

import math
from dataclasses import replace
from s2r_margin.timing import Pair
from s2r_margin.timing_intent import IntentGate
from s2r_margin.timing_run import score,run,prepare
from s2r_margin.timing_source import np, Image, truth, inject


def picture(k,rate=0):
    stamp=k*100*M
    return Pair((k,k),(stamp,stamp-M),(0,0),(stamp,stamp),
        (str(k)+'a',str(k)+'b'),(rate,rate))


def prepare_gate(gate=Gate,limit=700):
    g=gate()
    for i in range(0,limit+1,5):
        g.sample(i*M,i*M,.2 if i<=100 else 0.)
        if i%100==0:g.pair(i*M,picture(i//100,10 if i==100 else 0.))
    return g


class GateBehaviour(unittest.TestCase):
    def test_one_shot(self):
        g=prepare_gate()
        self.assertEqual(g.check(700*M),('quiet',True))
        self.assertEqual(g.check(714*M),('quiet',False))

    def test_first_shot_needs_turn(self):
        g=prepare_gate()
        g.active=False
        self.assertEqual(g.check(700*M),('quiet',False))

    def test_boundary_age(self):
        g=prepare_gate()
        self.assertEqual(g.status(720*M),'quiet')
        self.assertEqual(g.status(720*M+1),'imu_silent')

    def test_revoke(self):
        g=prepare_gate()
        g.sample(705*M,705*M,.051)
        self.assertEqual(g.check(705*M),('turning',False))

    def test_recover_short(self):
        g=prepare_gate()
        g.sample(710*M,710*M,.05)
        self.assertEqual(g.check(710*M),('quiet',True))

    def test_out_of_order(self):
        g=prepare_gate()
        with self.assertRaises(ValueError):g.status(600*M)

    def test_bad_tick(self):
        g=prepare_gate()
        g.sample(704*M,699*M,0)
        self.assertFalse(g.active)
        self.assertNotEqual(g.status(704*M),'quiet')

    def test_board_gap(self):
        g=prepare_gate()
        g.sample(711*M,711*M,0)
        self.assertEqual(g.check(711*M),('imu_sequence',False))

    def test_imu_invalid(self):
        g=prepare_gate()
        g.sample(705*M,705*M,float('nan'))
        self.assertEqual(g.check(705*M),('imu_invalid',False))

    def test_pending(self):
        g=prepare_gate()
        g.sample(720*M,705*M,0.)
        g.sample(740*M,710*M,0.)
        self.assertEqual(g.status(740*M),'imu_pending')

    def test_image_stale(self):
        g=prepare_gate()
        for i in range(705,861,5):g.sample(i*M,i*M,0.)
        self.assertEqual(g.check(860*M),('image_silent',False))

    def test_not_delivered(self):
        g=prepare_gate()
        with self.assertRaises(ValueError):g.pair(700*M,picture(8))

    def test_bad_image(self):
        p=picture(8)
        for altered,why in (
            (replace(p,valid=False),'invalid'),
            (replace(p,seq=(8,9)),'desync'),
            (replace(p,uncertainty=(9*M,M)),'desync'),
            (replace(p,seq=(9,9)),'sequence'),
            (replace(p,stamp=(410*M,409*M)),'image_old'),
            (replace(p,digest=picture(7).digest),'repeat'),
            (replace(p,rates=(20,0)),'disagree'),
            (replace(p,rates=(5,5)),'image_motion'),
            (replace(p,rates=(math.inf,4)),'invalid')):
            with self.subTest(why):
                g=prepare_gate()
                for i in range(705,801,5):g.sample(i*M,i*M,0.)
                g.pair(800*M,altered)
                self.assertEqual(g.check(800*M),(why,False))

    def test_yaw_veto(self):
        g=prepare_gate(IntentGate)
        self.assertEqual(g.check(700*M),('missing_yaw',False))
        g.command(700*M,.011)
        self.assertEqual(g.check(700*M),('active_yaw',False))
        g.command(700*M,.01)
        self.assertEqual(g.check(700*M),('quiet',True))
        for i in range(705,786,5):g.sample(i*M,i*M,0.)
        self.assertEqual(g.check(785*M),('missing_yaw',False))

    def test_parallel(self):
        g=prepare_gate(IntentGate,605)
        g.command(605*M,0.)
        self.assertEqual(g.check(605*M),('quiet',True))
        strict=prepare_gate(Gate,605)
        self.assertEqual(strict.check(605*M),('overlap',False))

    def test_anchored_replay(self):
        imu=[(i*M,i*M,.2 if i<=100 or i>=800 else 0.) for i in range(0,901,5)]
        images=[Image(picture(i,10 if i==1 else 0.),M,i>=7,i==7) for i in range(10)]
        d=imu,[(0,0.)],images,0,901*M
        now,ref,intent,events=truth(d)
        self.assertEqual(events,[(605*M,800*M)])
        input_stream=prepare(d,('clean',0,0,0))
        mat=run(now.tolist(),*input_stream)
        clipped=run(now[:703].tolist(),imu[:141],input_stream[1][:8])
        np.testing.assert_array_equal(mat[:703],clipped)
        counts,latency=score(now,ref,intent,events,mat,0)
        self.assertEqual(counts[-1]['matched'],1)
        self.assertEqual(counts[-1]['false'],0)
        self.assertGreater(counts[0]['false'],0)
        self.assertEqual(latency[-1]['delay_ms'],96.)
        _,pairs=inject(d,('right_late',1,7,700*M))
        self.assertLess(len(pairs),len(images))
