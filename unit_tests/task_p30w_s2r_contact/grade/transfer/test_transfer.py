import unittest
import numpy as np

class Fit1Transfer(unittest.TestCase):
    def test_offsets(self):
        from s2r_contact.grade_transfer import split
        q=np.ones((16,6))
        x=list(split(q,-q))
        self.assertEqual([(a,b) for _,a,b in x],[(0,8),(8,11),(11,40)])
        for k,delay in enumerate([8]*4+[0]*8+[11]*4):
            frame=np.concatenate([np.tile(u[k,:],(b-a,1)) for u,a,b in x])
            self.assertTrue((frame[:delay]==-1.).all() and (frame[delay:]==1.).all())

    def test_world(self):
        from s2r_contact.grade_transfer import configure,gc
        w,_=gc.ramp(gc.unseen()[2],2)
        pose=w.data.qpos.copy()
        cfg=configure(w)
        self.assertEqual(cfg['damping'],[.05]*4)
        self.assertEqual(cfg['dry'],[.45]*4)
        self.assertEqual(cfg['armature'],[.015]*4)
        np.testing.assert_array_equal(w.data.qpos,pose)

class Fit1Phase(unittest.TestCase):
    def test_first_sample_before_delay(self):
        from s2r_contact.grade_transfer_check import old_hold
        mask=np.array([False,False,True,True,False,False,True])
        np.testing.assert_array_equal(old_hold(mask),[False,False,False,True,True,False,False])
