import unittest
from s2r_rgb import feed
from s2r_rgb.inputs import MS
def fixture(i,kind='no_alarm'):
    return dict(batch=i,ready_ns=i*100*MS,age_ns=185*MS,pair=True,ref=True,gap_ms=100,
                sync_ns=5*MS,alarm=kind!='no_alarm',near=int(kind=='near'),uncertain=int(kind=='uncertain'),
                obstacle=kind=='obstacle',retained=False,boot=0,window=7,seq=dict(video0=i,video2=i))
class Feed(unittest.TestCase):
    def build(self,rows,mode='person_only'):
        self.assertTrue(callable(feed.Buffer))
        return feed.Buffer(rows,mode)
    def test_after_ready_and_missing(self):
        g=self.build([fixture(0),fixture(1,'uncertain'),fixture(2)])
        self.assertEqual(g.consume(0)['reason'],'no_alarm')
        self.assertEqual(g.consume(99)['reason'],'no_alarm')
        self.assertEqual(g.consume(100)['reason'],'uncertain')
        self.assertEqual(g.consume(200)['reason'],'no_alarm')
        self.assertFalse(g.consume(450)['invalid'])
        self.assertTrue(g.consume(451)['invalid'])
    def test_arrivals_not_last_only(self):
        g=self.build([fixture(0),fixture(1,'near'),fixture(2)])
        g.consume(0)
        self.assertEqual(g.consume(200)['reason'],'near')
    def test_stale_or_mixed(self):
        for k,v in [('age_ns',250*MS+1),('boot',1),('window',9),('pair',False),('seq',dict(video0=0,video2=1))]:
            g=self.build([fixture(0),{**fixture(1),k:v}])
            g.consume(0)
            self.assertTrue(g.consume(100)['invalid'])
    def test_scopes(self):
        for scope,want in [('dual','obstacle'),('person_only','no_alarm')]:
            g=self.build([fixture(0,'obstacle')],scope)
            self.assertEqual(g.consume(0)['reason'],want)
        with self.assertRaises(ValueError):self.build([fixture(0)],'frontonly')
    def test_stop_without_range(self):
        from patrol30.dispatch import Dispatch
        from contextlib import closing
        with closing(Dispatch('RGBNoRange',':memory:')) as graph:
            self.assertTrue(callable(feed.dispatch))
            r=feed.dispatch(graph,0,True,dict(reason='no_alarm',invalid=False),proof=None)
            self.assertFalse(r['permit'])
            self.assertIn('STOP',r['effects'])
    def test_clear_after_hazard(self):
        from patrol30.dispatch import Dispatch
        from contextlib import closing
        with closing(Dispatch('RGBRestore',':memory:')) as graph:
            self.assertTrue(callable(feed.dispatch))
            def tick(t,reason,proof):
                return feed.dispatch(graph,t,True,dict(reason=reason,invalid=False),proof=proof)
            tick(0,'no_alarm',True)
            self.assertTrue(tick(200,'no_alarm',True)['permit'])
            self.assertFalse(tick(400,'uncertain',True)['permit'])
            for t in range(600,3000,200):self.assertFalse(tick(t,'no_alarm',None)['permit'])
            for t in range(3000,5000,200):self.assertFalse(tick(t,'no_alarm',True)['permit'])
            self.assertTrue(tick(5000,'no_alarm',True)['permit'])
    def test_full_age_at_use(self):
        self.assertTrue(callable(feed.Buffer))
        b=feed.Buffer([fixture(0),fixture(1)],'dual')
        self.assertFalse(b.consume(65)['invalid'])
        self.assertTrue(b.consume(66)['invalid'])
        self.assertTrue(b.consume(100)['invalid'])
    def test_fail_if_not_pair(self):
        self.assertTrue(callable(feed.Buffer))
        b=feed.Buffer([{**fixture(0),'seq':dict(video0=0)}],'dual')
        self.assertTrue(b.consume(0)['invalid'])
