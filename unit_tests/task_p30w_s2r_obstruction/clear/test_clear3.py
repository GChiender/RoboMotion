"""C3, intervention timing and invalid data."""
import unittest
import math
import numpy as np
from s2r_obstruction.clear import audit


class Insertion(unittest.TestCase):
    path=[[2,3,0],[4,3,0],[6,3,0]]
    scene={'size':[8,6],'boxes':[]}
    marker=[[2.9,2.99,3.1,3.01,.001]]

    def test_change_at_exact_pose(self):
        for start in (None, 1, 2, 3):
            r=audit(self.scene,self.marker,self.path,start)
            self.assertTrue(r['safe'])
        r=audit(self.scene,self.marker,self.path,0)
        self.assertTrue(r['contact'])
        self.assertEqual(r['obstacle'],'extra:0')

    def test_new_object_visible_at_final_stop(self):
        end=[[5.98,2.8,6.02,3,1]]
        r=audit(self.scene,end,self.path,2)
        self.assertTrue(r['contact'])
        self.assertEqual(r['row'],2)
        self.assertEqual(r['obstacle'],'extra:0')

    def test_no_earlier_uncertainty_penalty_on_final_contact_free_event(self):
        end=[[6.4975,2.8,6.8,3,1]]
        r=audit(self.scene,end,self.path,2)
        self.assertAlmostEqual(r['sampled_m'],.0005)
        self.assertTrue(r['safe'])

    def test_invalid_start(self):
        for start in (-1,4,1.2,False):
            with self.subTest(start=start),self.assertRaises(ValueError):
                audit(self.scene,self.marker,self.path,start)

    def test_invalid_height_or_bounds(self):
        for b in ([2,2,1,3,1],[2,2,3,3,0],[2,2,3,math.inf,1],[2,2,3,3],[-1,0,3,3,1]):
            with self.subTest(box=b),self.assertRaises(ValueError):
                audit(self.scene,[b],self.path,0)

    def test_invalid_poses(self):
        for path in ([],[[0,1]],[[1,1,math.nan]],np.ones((2,2,3))):
            with self.subTest(path=path),self.assertRaises(ValueError):
                audit(self.scene, [], path, None)

    def test_dims_and_inputs(self):
        for size in ([0,1],[1,math.nan],[-1,1],[3,4,5]):
            with self.subTest(size=size),self.assertRaises(ValueError):
                audit({'size':size,'boxes':[]}, [], self.path, None)
        path=np.array(self.path, float)
        r=audit(self.scene, self.marker, path, np.int64(1))
        np.testing.assert_array_equal(path,self.path)
        self.assertTrue(r['safe'])
        self.assertTrue(all(type(v) in (str,int,float,bool) for v in r.values()))
