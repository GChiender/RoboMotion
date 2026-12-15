import unittest
import numpy as np
from s2r_jointloop import land_sparse as sparse
from s2r_jointloop.land_camera import render

class Sparse(unittest.TestCase):
    def setUp(self):
        self.q=[2.,3.5,.58,1.,0.,0.,0.]
        self.scene=dict(size=[9,7],boxes=[[4.,2.,4.5,5.,1.1]])

    def test_only_walls(self):
        bare=sparse.bare(self.scene)
        self.assertEqual(bare['boxes'],[])
        self.assertEqual(len(self.scene['boxes']),1)
        view=render(bare,0,self.q,noise=False)['depth_mm']
        self.assertEqual(view[0,96],6750)

    def test_parallel_with_strong_signal(self):
        outcomes=sparse.parallel()
        self.assertGreaterEqual(len(outcomes),16)
        self.assertTrue(all(row['valid_points']>200 for row in outcomes))
        self.assertTrue(all(row['reason']=='degenerate' for row in outcomes))
        self.assertFalse(any(row['allow'] for row in outcomes))
