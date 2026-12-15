import unittest
from s2r_initial import sites

class TestSites(unittest.TestCase):
    def test_twelve(self):
        s=sites.layouts()
        self.assertEqual([v['id'] for v in s],[f'P{i}' for i in range(65,77)])
        self.assertEqual(len({v['family'] for v in s}),12)
        for v in s:
            self.assertEqual(len(v['points']),3)
            self.assertEqual(len(v['objects']),len(v['boxes']))
            self.assertGreaterEqual(len(v['objects']),2)
    def test_route(self):
        rows=sites.validate(sites.layouts())
        self.assertEqual(len(rows),12)
        for r in rows:
            self.assertGreaterEqual(r['tasks'],7)
            self.assertGreater(r['length_m'],10.)
    def test_mirror(self):
        s=sites.layouts()
        x=s[0];w=x['size'][0]
        s[1].update(size=x['size'],boxes=[[w-c,b,w-a,d,h] for a,b,c,d,h in x['boxes']])
        with self.assertRaisesRegex(ValueError,'duplicate'):sites.validate(s)
    def test_bad_goal(self):
        s=sites.layouts()
        s[0]['points'][1]=[0.,0.]
        with self.assertRaises(ValueError):sites.validate(s)
    def test_frozen_matrix(self):
        from s2r_initial import sites_run as run
        from pathlib import Path
        jobs=run.matrix(Path('/dummy'))
        self.assertEqual(len(jobs),24)
        self.assertEqual({(j[1]['id'],j[3]) for j in jobs},{(f'P{i}',m) for m in ('sr9','fit1') for i in range(65,77)})
        self.assertTrue(all(j[2]=='flat' and j[4:] == ('clean',900000) for j in jobs))

class TestReception(unittest.TestCase):
    def test_bound(self):
        from s2r_initial.sites_check import lower
        import numpy as np
        room={'size':[10,10],'boxes':[[4.,4.,6.,6.,1.]]}
        self.assertAlmostEqual(lower(room,np.array([[3,4],[3,5]],float)),.5)
        self.assertLessEqual(lower(room,np.array([[3,5],[7,5]],float)),0)
    def test_hold(self):
        from s2r_initial.sites_check import success
        v=dict(reason='complete',panels=3,steps=11,ack=11,bad_resume=0,unsafe=0,false_ack=0,valid_ids=True,
               restarts=1,collision=None,issue=None,final_still=1,bound_m=.68,valid_return=True)
        self.assertTrue(success(v))
        for k,x in [('valid_ids',False),('final_still',0),('bad_resume',1),('panels',2),('ack',10),('bound_m',.659)]:
            self.assertFalse(success({**v,k:x}))
