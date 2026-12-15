import unittest
import numpy as np
from s2r_contactfit.latency_sources import declarations


class Transition(unittest.TestCase):
    def setUp(self):
        self.u=np.zeros((3,16,7))
        self.w=dict(target=self.u,onset=12,target_send_ns=np.array([10,12,14]),
                    target_mono_ns=np.array([20,30,40]),joint_names=list(range(16)))

    def test_heartbeat(self):
        self.u[1,:,6]=100
        self.assertEqual([],declarations(self.w)['changes'])

    def test_axis(self):
        self.u[1,7,:]=100
        q=declarations(self.w)['changes']
        self.assertEqual([(7,12,30)],[(r['joint'],r['send_ns'],r['mono_ns'])for r in q])

    def test_future(self):
        self.u[2,1,5]=1
        self.assertEqual([],declarations(self.w)['changes'])

    def test_multi(self):
        self.u[1,1,5]=1
        self.u[1,10,0]=1
        self.assertEqual([1,10],[r['joint']for r in declarations(self.w)['changes']])
