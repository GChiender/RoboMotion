import unittest,math
from s2r_blind import extension,world
from s2r_async.lease import Fresh,MS
class Boundaries(unittest.TestCase):
    def test_shifts(self):
        for x in (1.,1.2):
            start=[x,4.]
            for d in (0.,.4,.401):
                v=extension.moved([.18,.24,-.2],(x+d,4.),start,start)
                self.assertAlmostEqual(math.hypot(*v[:2]),.3 if d>.4 else .1)
                self.assertEqual(v[2],-.2)
            self.assertEqual(extension.moved([.2,0.,0.],start,[x,3.7],start)[0],.2)
    def test_repeat(self):
        g=Fresh()
        for t in (0,20):
            r=g.tick(t*MS,[(0,0,0,0,(0,0),True)])
        self.assertEqual(r['fault'],'sequence')
    def test_slit(self):
        c=dict(shade=250,lift=1600,slit=True)
        for t in (250,799,900,1599):self.assertTrue(world.cover(c,t))
        for t in (249,800,899,1600):self.assertFalse(world.cover(c,t))
    def test_unseen(self):
        c=dict(shade=225,lift=1200,slit=False,side=1,width=26)
        p=(0.,0.,0.)
        self.assertTrue(world.hidden(c,500,p,(1.,-.68)))
        self.assertFalse(world.hidden(c,500,p,(1.,.68)))
        self.assertFalse(world.hidden(c,1250,p,(1.,-.68)))
        self.assertFalse(world.hidden(c,600,p,(-.8,-.68)))
    def test_drop(self):
        g=Fresh()
        for t in range(0,460,20):
            r=g.tick(t*MS,[(t//100,t*MS,t*MS,0,(0,0),True)] if t in (0,100,200) else [])
        self.assertEqual(r['fault'],'image_deadline')
        self.assertFalse(r['valid'])
    def test_clear(self):
        g=Fresh()
        for t in range(0,720,20):
            flags=(2 if t in (200,400) else 0,0)
            r=g.tick(t*MS,[(t//100,t*MS,t*MS,0,flags,True)] if t%100==0 else [])
            self.assertEqual(r['valid'],t>=700)
