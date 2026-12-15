import unittest
from s2r_provenance.texture_idle import score

def frame(x=.995,status='ok'):
    return dict(ncc=x,support=8,status=status)

class Idle(unittest.TestCase):
    def test_three(self):
        self.assertEqual(score([frame(.996),frame(),frame(.997),frame(.998)]),[None,None,.995,.995])
    def test_unknown(self):
        self.assertEqual(score([frame(),frame(status='imu_unknown'),frame(),frame()]),[None]*4)
    def test_sparse(self):
        self.assertEqual(score([frame(),dict(frame(),support=5),frame()]),[None]*3)
    def test_reset(self):
        self.assertEqual(score([frame(),frame(),frame(.7),frame(),frame(),frame()]),
            [None,None,None,None,None,.995])
