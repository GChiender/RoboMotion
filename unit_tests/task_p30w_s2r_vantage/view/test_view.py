import numpy as np
from unittest import TestCase
from s2r_vantage import view


class Diagram(TestCase):
    def test_include_occupied_zone(self):
        q=np.array([[1.,4.],[2.,3.]])
        lo,hi=view.bounds(q,np.array([0.,np.pi/2]))
        np.testing.assert_allclose(lo,[.6,2.6])
        np.testing.assert_allclose(hi,[2.9,4.9])

    def test_invalid_pose(self):
        with self.assertRaises(ValueError):
            view.bounds(np.zeros((3,2)),np.zeros(2))
        with self.assertRaises(ValueError):
            view.bounds(np.zeros((3,2)),np.array([1.,0.,np.nan]))

    def test_target_moves_while_pose_holds(self):
        q=np.zeros((28001,7))
        q[:,3]=1.
        c=dict(target=True,start=2000,at=1000,side=1,distance=1.,anchor=(0.,0.,0.),shade=-1,lift=-1,slit=False,width=25,kind='sudden')
        a,xy,spans=view.body(q,c)
        self.assertEqual(spans,[[6000,8880],[11080,13960]])
        self.assertEqual(a['occupied'],2880.)
        self.assertEqual(a['duration'],0.)
        self.assertAlmostEqual(a['minimum'],363.)
        self.assertAlmostEqual(xy[1,2880],.72)

    def test_bad_map_or_event(self):
        import copy
        p=dict(start=[1.,4.],id='N411',points=[[1.,3.],[3.,3.],[3.,4.]])
        c=dict(kind='sudden',target=True,condition='matched',shade=-1,lift=-1)
        r=dict(status='SIMULATE',cells=[[0]*5]*21,legs=[[a] for a in p['points']+[p['start']]])
        src=dict(branch='detour',horizon=14000,home=p['start'],maps={'N411':p},
            conditions={'avoid_matched':{'N411':c}},closures={'N417':dict(status='REVIEW'),'N411':r})
        def verify(j):return view.match(j,src,'old','N411','avoid_matched')
        self.assertEqual(verify(src)[0],c)
        for path in [('maps','N411','id'),('conditions','avoid_matched','N411','condition'),('closures','N417','status')]:
            other=copy.deepcopy(src)
            cur=other
            for k in path[:-1]:cur=cur[k]
            cur[path[-1]]='changed'
            with self.assertRaises(ValueError):
                verify(other)
