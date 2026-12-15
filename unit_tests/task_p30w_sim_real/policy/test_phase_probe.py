import unittest
import numpy as np
from phase_probe import sensors, influence, phase_bound, infer, case, TRIALS


class Toy:
    def __init__(self):
        self.history=0.

    def step(self,omega,gravity,q,dq,cmd,previous):
        result=np.zeros((16,6))
        result[0,0]=self.history + q + (0. if previous is None else previous)
        result[12,1]=dq
        self.history=q
        return result

    def previous_action(self,x):
        return np.r_[x[:12,0]/.25,x[12:,1]/5]


class Probe(unittest.TestCase):
    def test_strictly_before(self):
        np.testing.assert_array_equal(sensors(np.arange(1,10),np.array([4,9]),3),[[3-1,2-1,1-1],[7,6,5]])

    def test_missing(self):
        with self.assertRaises(ValueError):
            sensors(np.arange(1,10),np.array([3,9]),3)

    def test_reversed(self):
        with self.assertRaises(ValueError):
            sensors(np.arange(10,1,-1),np.array([8]),3)

    def test_overlap_and_clipping(self):
        hit=np.zeros(16,dtype=bool)
        hit[[1,4,15]]=True
        self.assertEqual(list(np.flatnonzero(influence(hit))),[1,2,3,4,5,6,7,8,15])

    def test_equal_phase_cannot_choose_different_label(self):
        r=phase_bound(np.array([1,2,2,5]),np.array([False,True,False,True]))
        self.assertEqual(r.get('wrong'),1)

    def test_low_or_high(self):
        for label in [np.ones(3,dtype=bool),np.zeros(3,dtype=bool)]:
            self.assertEqual(phase_bound(np.array([1,2,3]),label).get('wrong'),0)

    def test_physical_scales_and_history_branch(self):
        actor=Toy()
        # 0.05 rad deviation on one leg is larger in action units than .2 rad/s on a wheel.
        signals=[(None,None,.05,0,None),(None,None,0,.2,None)]
        target=np.zeros((16,6))
        r=infer(actor,signals,target,None)
        self.assertEqual(r.get('best'),1)
        self.assertAlmostEqual(r['cost'][1],.04)
        self.assertEqual(actor.history,0.)
        r2=infer(r['actor'],[(None,None,.08,0,None),(None,None,.03,0,None)],target,-.03)
        self.assertEqual(r2['best'],1)
        self.assertAlmostEqual(r2['cost'][1],0.)
        self.assertEqual(r2['actor'].history,.03)

    def test_ties_visible(self):
        r=infer(Toy(),[(None,None,0,0,None)]*2,np.zeros((16,6)),None)
        self.assertEqual(r.get('matches'),2)



class DevelopmentReadback(unittest.TestCase):
    def test_left_history(self):
        r,v=case(TRIALS[2])
        self.assertEqual(r.get('ticks'),568)
        self.assertEqual(r['latest']['mismatch'],95)
        self.assertEqual(r['posterior']['mismatch'],0)
        self.assertEqual(r['ambiguous_or_unmatched'],0)
        self.assertEqual(int((v['lag_joint']==1).sum()),20)
        np.testing.assert_array_equal(v['lag_imu'],0)
        np.testing.assert_array_equal(v['affected'],v['latest_error'])
        self.assertEqual(r['sequence_change_index'],[457])
        self.assertEqual(int(v['target_gap_ns'][457]),149333)
        self.assertEqual(r['old_despite_adjacent_order'],19)
        self.assertFalse(r['independent_validation'])

    def test_right_always_previous(self):
        r,v=case(TRIALS[1])
        self.assertEqual(r.get('ticks'),483)
        self.assertEqual(r['latest']['mismatch'],483)
        self.assertEqual(r['previous']['mismatch'],0)
        np.testing.assert_array_equal(v['lag_joint'],1)
        np.testing.assert_array_equal(v['lag_imu'],0)
        self.assertTrue((v['chosen_joint_ns']<v['target_ns']).all())
        self.assertTrue((v['chosen_imu_ns']<v['target_ns']).all())

    def test_reject_unlisted(self):
        with self.assertRaises(ValueError):
            case('other')
