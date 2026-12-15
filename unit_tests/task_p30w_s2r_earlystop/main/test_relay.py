import unittest
from types import SimpleNamespace
from s2r_earlystop import relay

class TestRelay(unittest.TestCase):
    def test_watch(self):
        c=SimpleNamespace(clear=True)
        with relay.inhibit(c,'watch'):
            self.assertFalse(c.clear)
        self.assertTrue(c.clear)
    def test_free_passes_only_existing(self):
        for phase in ['free','held']:
            for b in [False,True]:
                c=SimpleNamespace(clear=b)
                with relay.inhibit(c,phase):self.assertIs(c.clear,b)
                self.assertIs(c.clear,b)
    def test_rejected_input(self):
        for phase in ['review','bad',None]:
            c=SimpleNamespace(clear=True)
            with relay.inhibit(c,phase):self.assertFalse(c.clear)
    def test_incoming(self):
        row=['V905',6280,6360,False,'ok',True,'ok',True,False]
        rows=[['V905',k,k+80,False,'ok',False,'ok',False,False] for k in range(-120,6280,50)]+[row]
        bus=relay.Relay('V905','forecast',rows)
        c=SimpleNamespace(clear=True)
        for t in range(0,6380,20):
            bus.read(t)
            with relay.inhibit(c,bus.guard.phase):self.assertEqual(c.clear,t<6360)
