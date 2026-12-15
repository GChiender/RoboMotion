import unittest
from s2r_earlystop.panel import make
from s2r_foresight import panel

class Proof(unittest.TestCase):
    def test_photo_alone(self):
        im=make('alarm',9630902,'stuck',2)
        g=panel.Review('W109')
        self.assertTrue(g.observe(100,1,'a',im))
        self.assertFalse(g.consume(1500,1,'a',im,True))
        self.assertEqual(g.reason,'missing')

from dataclasses import replace

def pair(t):
    return tuple(panel.Contact(t,'W109/1/contact',j,s,s+20,True,False) for j,s in ((1,1200),(2,1400)))

class Samples(unittest.TestCase):
    def trial(self,mutate,close=1500):
        im=make('normal',2)
        g=panel.Review('W109',lambda t:lambda now:mutate(*pair(t)))
        return g.observe(100,1,'a',im) and g.consume(close,1,'a',im,True)

    def test_good(self):
        self.assertTrue(self.trial(lambda x,y:(x,y)))
    def test_alarm(self):
        self.assertFalse(self.trial(lambda x,y:(x,replace(y,tripped=True,running=False))))
    def test_incoherent(self):
        self.assertFalse(self.trial(lambda x,y:(x,replace(y,tripped=True))))
        self.assertFalse(self.trial(lambda x,y:(replace(x,running=False),y)))
        self.assertFalse(self.trial(lambda x,y:(x,replace(y,running=1))))
    def test_wrong_station(self):
        self.assertFalse(self.trial(lambda x,y:(replace(x,source='W109/2/contact'),y)))
    def test_old_ticket(self):
        self.assertFalse(self.trial(lambda x,y:(x,replace(y,ticket=replace(y.ticket)))))
    def test_counter(self):
        for val in (1,3,False):
            self.assertFalse(self.trial(lambda x,y:(x,replace(y,sequence=val))))
    def test_sample_count(self):
        for value in (None,(),0):
            self.assertFalse(self.trial(lambda x,y:value))
        self.assertFalse(self.trial(lambda x,y:(x,)))
        self.assertFalse(self.trial(lambda x,y:(x,y,y)))
    def test_age(self):
        self.assertTrue(self.trial(lambda x,y:(x,y),1600))
        self.assertFalse(self.trial(lambda x,y:(x,y),1601))
    def test_received(self):
        self.assertFalse(self.trial(lambda x,y:(x,y),1419))
        self.assertTrue(self.trial(lambda x,y:(x,y),1420))
        self.assertFalse(self.trial(lambda x,y:(x,replace(y,receive_ms=1399))))
        self.assertFalse(self.trial(lambda x,y:(replace(x,receive_ms=1420),y)))
    def test_separation(self):
        for delta,ok in [(199,False),(200,True),(400,True),(401,False)]:
            self.assertEqual(self.trial(lambda x,y:(replace(x,sample_ms=1400-delta),y)),ok)

class Binding(unittest.TestCase):
    def setUp(self):
        self.im=make('normal',77)
        self.r=panel.Review('W109',lambda t:lambda now:pair(t))
    def test_once(self):
        g=self.r
        self.assertTrue(g.observe(100,1,'a',self.im))
        self.assertTrue(g.consume(1500,1,'a',self.im,True))
        self.assertFalse(g.consume(1500,1,'a',self.im,True))
    def test_order(self):
        self.assertFalse(self.r.observe(100,2,'a',self.im))
    def test_attempt(self):
        g=self.r
        self.assertTrue(g.observe(100,1,'a',self.im))
        self.assertFalse(g.observe(120,1,'a',self.im))
        self.assertFalse(g.consume(1500,1,'a',self.im,True))
    def test_pixels(self):
        g=self.r
        self.assertTrue(g.observe(100,1,'a',self.im))
        self.assertFalse(g.consume(1500,1,'a',make('normal',471),True))
    def test_action(self):
        g=self.r
        self.assertTrue(g.observe(100,1,'a',self.im))
        self.assertFalse(g.consume(1500,1,'b',self.im,True))
    def test_denial_sticky(self):
        g=self.r
        self.assertTrue(g.observe(100,1,'a',self.im))
        self.assertFalse(g.consume(1500,1,'a',self.im,False))
        self.assertFalse(g.consume(1500,1,'a',self.im,True))
    def test_hold(self):
        g=self.r
        self.assertFalse(g.observe(100,1,'a',make('alarm',1)))
        self.assertFalse(g.observe(200,1,'b',self.im))
    def test_strict_types(self):
        self.assertFalse(self.r.observe(100,True,'a',self.im))

class Whole(unittest.TestCase):
    def test_mutation_during_poll(self):
        im=make('normal',1)
        def read(t):
            def poll(_):
                im.putpixel((0,0),(251,42,7))
                return pair(t)
            return poll
        g=panel.Review('W109',read)
        self.assertTrue(g.observe(100,1,'a',im))
        self.assertFalse(g.consume(1500,1,'a',im,True))

    def test_no_reentry(self):
        second=[]
        def read(t):
            def poll(_):
                second.append(g.observe(200,1,'b',make('normal',55)))
                return pair(t)
            return poll
        im=make('normal',1)
        g=panel.Review('W109',read)
        self.assertTrue(g.observe(100,1,'a',im))
        self.assertFalse(g.consume(1500,1,'a',im,True))
        self.assertEqual(second,[False])

    def test_upstream_and_timeout(self):
        for now,ok in [(3100,True),(3101,False)]:
            def read(t):
                return lambda end:tuple(replace(x,sample_ms=x.sample_ms+end-1500,receive_ms=x.receive_ms+end-1500) for x in pair(t))
            g=panel.Review('W109',read)
            im=make('normal',1)
            self.assertTrue(g.observe(100,1,'a',im))
            self.assertEqual(g.consume(now,1,'a',im,True),ok)
            self.assertEqual(g.finish(True),'REVIEW')

    def test_reader_failure(self):
        for reader in [lambda t:1/0,lambda t:lambda ms:1/0]:
            g=panel.Review('W109',reader)
            im=make('normal',1)
            accepted=g.observe(100,1,'a',im) and g.consume(1500,1,'a',im,True)
            self.assertFalse(accepted)
            self.assertEqual(g.reason,'source_error')
