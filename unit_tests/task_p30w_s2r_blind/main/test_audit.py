from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from s2r_blind import audit,observe,world,transfer,replay
from s2r_jointloop import sight
from s2r_visibility.edges import quick
from s2r_impact import spacing,score

class Evidence(unittest.TestCase):
    def test_independent(self):
        rng=np.random.default_rng(636)
        frames=[Image.fromarray(rng.integers(0,256,(54,96,3),dtype=np.uint8))]
        for left in (True,False):
            for width in (9,10,11,12,13,26):
                for height in (27,54):
                    im=sight.image((0,0,0),None,0,False)
                    im.paste((101,101,98),(0 if left else 96-width,0,width if left else 96,height))
                    frames.append(im)
        for k,fn in enumerate((quick,observe.classify)):
            raw,code=audit.scores(np.stack([np.asarray(p) for p in frames]),k)
            self.assertEqual(code.tolist(),[fn(p,sight.interpret(p)) for p in frames])
    def test_bad_size(self):
        with self.assertRaises(ValueError):audit.scores(np.zeros((2,54,92,3),dtype=np.uint8),1)
    def test_no_mutation(self):
        im=sight.image((0,0,0),None,0,False)
        saved=im.tobytes()
        self.assertEqual(transfer.control(im,12,54,1),2)
        self.assertEqual(im.tobytes(),saved)
    def test_projection(self):
        c=dict(at=0,kind='sudden',side=1,start=7,anchor=(0.,0.,0.),target=True,
               distance=.67,shade=0,lift=400,width=18,slit=False)
        q=np.zeros((8001,7));q[:,3]=1.
        p,zone,raw,shade,hidden,gap,*_=audit.geometry(c,q)
        self.assertEqual((p.sum(),zone.sum()),(5760,5760))
        self.assertEqual(int(zone[0:40].sum()),26)
        self.assertAlmostEqual(float(gap.min()),33.)
        self.assertTrue(hidden[14] and zone[14])
        self.assertFalse(hidden[800])
        self.assertTrue(np.isinf(gap[0]))
    def test_corner(self):
        self.assertAlmostEqual(spacing.gap(.497,.448),0.)
        self.assertAlmostEqual(spacing.gap(.497+.03,.308+.04),-.09)
    def test_trigger_within_tick(self):
        z=np.zeros(120,dtype=int);z[37:68]=1;z[100:119]=1
        r=score.episodes(z,np.array([1,0,1]),np.array([0,1,0]))
        self.assertEqual(r,[dict(start=18.5,end=34.,overlap=1.5,missed=0),
                            dict(start=50.,end=59.5,overlap=9.5,missed=1)])
    def test_cases(self):
        self.assertEqual(replay.casekey(['bay','N417','wall','sector'])[0],'候位')
        for x in [('new','N415','reference','sector'),('entry','../','clear','lookout'),
                  ('entry','N418','wall','bypass'),('live','N415','open','sector')]:
            with self.assertRaises(ValueError):replay.casekey(x)
    def test_no_future(self):
        import inspect
        self.assertEqual(list(inspect.signature(observe.classify).parameters),['frame','baseline'])
        self.assertEqual(list(inspect.signature(quick).parameters),['frame','baseline'])
