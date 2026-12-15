import unittest
from s2r_sameworld.view import *
class Atlas(unittest.TestCase):
    def test_boundary(self):
        src=HERE/'连续/normal/V702'
        if not src.is_dir():self.skipTest('requires physical simulation evidence')
        rows=[];r=model(src,HERE/'物理',False,rows)
        item=single(src,r,rows[1],rows[0])
        timeline=[e[0] for e in item['track']]
        self.assertTrue({0,412200,415400,812600}<=set(timeline))
        self.assertEqual(len({x['pixels'] for x in item['photos']}),6)
        self.assertEqual(len(item['points']),3)
        self.assertEqual(len(item['jobs']),2)
    def test_old_trace(self):
        src=HERE/'连续/normal/V702'
        if not src.is_dir():self.skipTest('requires physical simulation evidence')
        with self.assertRaises(ValueError):single(src,dict(arm='normal',site='V702',source=one(src,'trace.npz').relative_to(src.parent.parent),trace='f'*64),[],[])
from s2r_sameworld.audit import model
