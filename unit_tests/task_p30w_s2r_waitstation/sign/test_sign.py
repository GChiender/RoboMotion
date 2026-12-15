from unittest import TestCase
import numpy as np
from s2r_waitstation import sign_math as S

class Recheck(TestCase):
    def launch(self,speed):
        t=np.arange(-32,2*len(speed),2,dtype=np.int64)*S.MS
        return S.opening(t,np.r_[np.zeros(16),speed],0,2*len(speed)*S.MS)
    def test_do_not_skip_reversal_to_later_positive(self):
        e=self.launch([-.1,.11,.2,0,.1,.1,.1])
        self.assertEqual(e['first_ns'],0)
        self.assertEqual(e['direction'],0)
    def test_direction(self):
        self.assertEqual(self.launch([.05,-.1,-.2,-.1])['direction'],-1)
        self.assertEqual(self.launch([.06,.09,.1])['direction'],1)
    def test_previous_and_confirmation_must_be_stable(self):
        d=dict(previous_ns=2,first_ns=4,confirm_ns=8)
        self.assertEqual(S.phase(d,(8,12)),'hold')
        self.assertEqual(S.phase(d,(0,2)),'walk')
        for bracket in [(3,5),(7,9),(1,3)]:
            self.assertEqual(S.phase(d,bracket),'ambiguous')
    def test_mode_phase(self):
        t=np.arange(6)*2
        m=np.repeat(np.array([5,5,3,3,3,5])[:,None],4,1)
        self.assertEqual(S.mode(t,m,1,9,2),(2,4))
        for j,k in [(1,0),(2,3),(3,2)]:
            b=m.copy()
            b[j,k]=8-b[j,k]
            with self.assertRaises(ValueError):S.mode(t,b,1,9,2)
        with self.assertRaises(ValueError):S.mode(t,m,1,9,1)
    def test_multiple_switches(self):
        t=np.arange(6)*2
        m=np.repeat(np.array([5,5,3,5,3,5])[:,None],4,1)
        with self.assertRaises(ValueError):S.mode(t,m,1,9,2)
    def test_signed_and_mode_contract(self):
        e=self.launch([0,.1,.2,.3])
        f=self.launch([0,-.1,-.2,-.3])
        hold=(10*S.MS,12*S.MS)
        walk=(-6*S.MS,-4*S.MS)
        self.assertEqual(S.assess(e,e,hold,hold,hold,True)['strict'],1)
        for other,x,y,z,quiet in [(f,hold,hold,hold,True),(e,hold,walk,walk,True),
                                  (e,hold,hold,walk,True),(e,hold,hold,hold,False)]:
            self.assertEqual(S.assess(e,other,x,y,z,quiet)['strict'],0)
    def test_exact_boundaries(self):
        e=self.launch([0,.1,.2,.3])
        f=self.launch([0,0,.1,.2,.3])
        hold=(10*S.MS,12*S.MS)
        for a,b in [(e,f),(f,e)]:
            self.assertEqual(S.assess(a,b,hold,hold,hold,True)['strict'],1)
        g=dict(f,first_ns=f['first_ns']+1)
        for a,b in [(e,g),(g,e)]:
            self.assertEqual(S.assess(a,b,hold,hold,hold,True)['strict'],0)
    def test_reject_duplicate_or_partial_roster(self):
        rows=[dict(clip='k',axis='m',arm=p,eligible=True,real_first_ns=1,real_direction=-1) for p in 'AB']
        for broken in [rows[:1],rows+rows[:1],[rows[0],dict(rows[1],real_direction=1)],
                       [rows[0],dict(rows[1],real_first_ns=2)]]:
            with self.assertRaises(ValueError):S.align(broken,'AB',{('k','m')})
    def test_same_trial_across_models_only(self):
        rows=[dict(clip='k',axis='m',arm=p,eligible=(p=='A'),real_first_ns=1,real_direction=-1) for p in 'AB']
        self.assertEqual(S.align(rows,'AB',{('k','m')}),set())
        rows[1]['eligible']=True
        self.assertEqual(S.align(rows,'AB',{('k','m')}),{('k','m')})
    def test_gap_or_moving_baseline(self):
        self.assertEqual(self.launch([0,0,0,0])['status'],'no_crossing')
        t=np.arange(-32,10,2)*S.MS
        self.assertEqual(S.opening(t,np.ones(len(t)),0,10*S.MS)['status'],'active_baseline')
        t=np.r_[np.arange(-32,-4,2),np.arange(0,10,2)]*S.MS
        self.assertEqual(S.opening(t,np.zeros(len(t)),0,10*S.MS)['status'],'board_gap')
