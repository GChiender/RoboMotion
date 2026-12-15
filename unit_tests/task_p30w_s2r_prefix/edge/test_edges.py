import unittest
import numpy as np
from s2r_prefix import edge_probe as p

class Attribution(unittest.TestCase):
    def test_overlap(self):
        t=np.arange(0,10,2)*1000000
        v=np.array([[0,.01,.02,.03,.04],[0,0,.02,.02,.02],
                    [0,0,.02,.02,.02],[0,0,0,0,0]])
        r=p.inspect(t,10*1000000,v,1,.02)
        self.assertEqual((r.get("full_ms"),r.get("without_ms"),r.get("isolated_ms"),r.get("own_ms")),(4,4,4,None))

    def test_reverse(self):
        t=np.arange(0,10,2,dtype=np.int64)
        v=np.full((4,5),.03)
        v[0,:2]=0
        self.assertIsNone(p.inspect(t,8,v,1,.02)['full_ms'])
        self.assertEqual(p.inspect(t,10,v,-1,.02)['full_back_ms'],.000004)
        self.assertIsNone(p.inspect(t,10,v,-1,.02)['full_ms'])

    def test_bad_input(self):
        with self.assertRaises(ValueError):p.inspect(np.array([1,1]),20,np.zeros((4,2)),1,.02)
        with self.assertRaises(ValueError):p.inspect(np.array([1,2]),20,np.full((4,2),np.nan),1,.02)

    def test_clock(self):
        t=np.array([0,10,20])
        u=np.broadcast_to(t[:,None,None],(3,16,6))
        delay=np.r_[np.ones(4,dtype=int)*4,np.zeros(12,dtype=int)]
        a=p.held(t,u,np.array([10,13,14]),delay)
        np.testing.assert_array_equal(a[:,0,1],[0,0,10])
        np.testing.assert_array_equal(a[:,4,1],[10,10,10])
        with self.assertRaises(ValueError):p.held(t,u,np.array([3]),delay)

    def test_preserve(self):
        a=np.arange(3*16*6).reshape(3,16,6)
        for mode in ('without','isolated','fixed'):
            s=p.freeze(a,1,mode,7)
            self.assertFalse(np.shares_memory(a,s))
            np.testing.assert_array_equal(s[0],a[0])
            for j in range(16):
                same=(j==7 and mode=='isolated') or (j!=7 and mode=='without')
                np.testing.assert_array_equal(s[2,j],a[2 if same else 0,j])
        with self.assertRaises(ValueError):p.freeze(a,1,'isolated',16)

class Comparison(unittest.TestCase):
    def test_empty_heart(self):
        from s2r_prefix.edge_score import competition
        t=np.arange(40)*2_000_000
        u=np.zeros((len(t),6))
        u[:,4:]=[5.,60.]
        u[16:,2]=.05
        u[20:,1]=.3
        r=competition(t,u,t[20],.1,0)
        self.assertEqual((r['prior30_changes'],r['previous_fields'],r['previous_ms']),(1,'effort',8))
        self.assertEqual(r['changed_fields'],'velocity')

    def test_bad_axis(self):
        from s2r_prefix.edge_score import event
        with self.assertRaises(ValueError):event(dict(joint_names=['same']*16))

    def test_interval(self):
        from s2r_prefix.edge_score import compatible,SIGN
        example=lambda u,sign=1:dict(status='estimated',interval_ms=[u-2.,u],channel='dq',**{SIGN:sign})
        a=compatible('FL_foot_joint',example(8.),example(10.))
        b=compatible('FL_foot_joint',example(8.),example(10.001))
        self.assertTrue(a['interval_4ms'])
        self.assertTrue(b['point_4ms'])
        self.assertFalse(b['interval_4ms'])
        self.assertEqual(compatible('FL_foot_joint',example(8.),example(8.,-1))['reason'],'different_sign')

    def test_opposite(self):
        from s2r_prefix.edge_score import compatible
        self.assertEqual(compatible('FL_foot_joint',dict(status='opposite_motion'),{})['reason'],'opposite_motion')
