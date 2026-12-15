import unittest
import numpy as np
from experiment import edge_results, dyn, MS


class PhaseEnd(unittest.TestCase):
    def test_no_false_opposite_from_confirmation_in_next_phase(self):
        t=1_796_983_000_000_000_000 + np.arange(90,dtype=np.int64)*2*MS
        cmd=np.zeros((len(t),16,7))
        cmd[:,:,5]=60.
        cmd[20:,0,2]=2.
        q=np.zeros((len(t),16))
        dq=q.copy()
        dq[59:,0]=-.05
        w=dict(joint_names=np.array(dyn.JOINTS),target_fields=np.array(dyn.TARGET_FIELDS),
               raw_target_send_ns=t,raw_target_mono_ns=t,raw_target=cmd,
               send_ns=t,mono_ns=t,q=q,dq=dq,state_num=np.full(q.shape,4096),err_num=q)
        inputs=(t[0],t[-1],None,t,cmd[:,:,:6],None,None,0)
        sim=dict(joint_names=w['joint_names'],t_ns=t,q=q,dq=dq)
        def check(end):
            return edge_results(w,inputs,sim,int(t[20]),int(t[end]))['joints'][0]
        self.assertEqual(check(63)['real']['status'],'opposite_motion')
        self.assertEqual(check(61)['real']['status'],'truncated')
        self.assertEqual(check(61)['sim']['status'],'truncated')
