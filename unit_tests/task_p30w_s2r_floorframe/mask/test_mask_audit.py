import unittest
import numpy as np
from s2r_floorframe.mask_audit import sample_index,coverage,visible_parts

class Audit(unittest.TestCase):
    def test_controls(self):
        raw=np.arange(0,200,20).reshape(-1,1)-100
        self.assertEqual(sample_index(raw,raw+20,40),(7,6))
    def test_skip(self):
        raw=np.arange(0,200,20).reshape(-1,1)-100
        with self.assertRaises(ValueError):sample_index(raw,raw+20,45)
        with self.assertRaises(ValueError):sample_index(raw,raw,40)
    def test_tally(self):
        from types import SimpleNamespace
        d=np.array([-1,0,1,2])
        model=SimpleNamespace(labels={0:'trunk',1:'leg',2:'wheel'})
        self.assertEqual(visible_parts(model,d,d>=1),dict(trunk=0,leg=1,wheel=1))
    def test_removed(self):
        ideal=np.zeros(360,bool);ideal[:10]=True
        self.assertEqual(coverage(ideal,ideal),(10,10,0))
        self.assertEqual(coverage(ideal,np.zeros(360,bool)),(10,0,10))
        with self.assertRaises(ValueError):coverage(ideal,~ideal)
    def test_actual_model_aggregation(self):
        from s2r_floorframe.mask_audit import candidates
        rows=[dict(site='trial',mount='C',z=.12,eligible=1,deg=i,mesh_part='-' if i<2 else 'FR_calf',mesh_mask=int(i>=2)) for i in range(4)]
        rows.append(dict(site='trial',mount='F',z=.12,eligible=1,deg=9,mesh_part='-',mesh_mask=0))
        self.assertEqual(candidates(rows,'trial','C','mesh'),{0:'-',1:'-',2:'FR_calf',3:'FR_calf'})
