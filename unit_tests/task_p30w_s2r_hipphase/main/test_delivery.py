import unittest
from s2r_hipphase.delivery import Queue
class TestDelivery(unittest.TestCase):
    def submit(self,g,stop=True):
        for t in [0,100,200]:
            g.step(t+100,stop)
            g.frame(t+100,t,0,'open',still=stop)
            for u in range(120,200,20):g.step(t+u,stop)
        return g.decide(600,600,0,False)
    def test_normal(self):
        for age in [100,120]:
            g=Queue(age,'normal')
            self.assertEqual(self.submit(g)['decision'],'go')
            self.assertEqual(g.rows[-1]['ready'],200+age)
    def test_no_early(self):
        g=Queue(120,'normal');g.frame(100,0,1,'open')
        self.assertFalse(g.rows);g.step(120,True)
        self.assertEqual(len(g.rows),1)
    def test_stuck(self):
        for d in [100,120]:
            g=Queue(d,'lag')
            self.assertEqual(self.submit(g)['decision'],'hold')
            self.assertEqual({r['reason'] for r in g.rows},{'image_stale'})
    def test_retry(self):
        g=Queue(100,'retry')
        self.assertEqual(self.submit(g)['decision'],'hold')
        self.assertEqual([r['count'] for r in g.rows],[0,1,2])
    def test_motion(self):
        g=Queue(120,'normal')
        self.assertEqual(self.submit(g,False)['decision'],'hold')
    def test_delays(self):
        for i in [0,90,119,130]:
            with self.assertRaises(ValueError):Queue(i,'normal')
    def test_reset(self):
        g=Queue(120,'normal')
        g.frame(100,0,0,'open')
        with self.assertRaises(ValueError):g.step(140,True)
