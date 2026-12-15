import unittest,inspect,math
import numpy as np
from s2r_clock import hold

class Decision(unittest.TestCase):
    def setUp(self):
        self.ms=5000
        self.pid='sim-event-1'
        self.proof=dict(stamp=4800,digest='f'*64,label='normal')
        self.ok=dict(stamp=4900,source='simulation',incident=self.pid,
                     digest=self.proof['digest'],exposure=4800,confirmed=True)
    def test_missing_defaults(self):
        self.assertFalse(hold.review({})['eligible'])
        self.assertFalse(hold.review(None)['eligible'])
        self.assertFalse(hold.confirmed(self.ms,self.pid,self.proof,None))
    def test_confirmation(self):
        self.assertTrue(hold.confirmed(self.ms,self.pid,self.proof,self.ok))
        for k,v in dict(stamp=5001,incident='other',source='unknown',digest='a',confirmed=1,exposure=4780).items():
            self.assertFalse(hold.confirmed(self.ms,self.pid,self.proof,dict(self.ok,**{k:v})))
        self.assertFalse(hold.confirmed(self.ms,self.pid,self.proof,dict(self.ok,stamp=4700)))
    def test_evidence(self):
        self.assertTrue(hold.normal(self.ms,self.proof))
        for bad in ({'label':'unknown'},{'label':'alarm'},{'stamp':5001},{'stamp':4499},{'digest':'bad'}):
            self.assertFalse(hold.normal(self.ms,dict(self.proof,**bad)))
    def test_full_sequence(self):
        seq=[(t,True) for t in range(3000,5001,20)]
        self.assertTrue(hold.continuous(self.ms,seq))
        self.assertFalse(hold.continuous(self.ms,seq[1:]))
        seq[0]=(3000,False)
        self.assertFalse(hold.continuous(self.ms,seq))
        seq[0]=(3020,True)
        self.assertFalse(hold.continuous(self.ms,seq))
    def test_heartbeat(self):
        seq=[(t,t) for t in range(3000,5001,20)]
        self.assertTrue(hold.connected(self.ms,seq))
        seq[-1]=(5000,4700)
        self.assertFalse(hold.connected(self.ms,seq))
    def test_flags(self):
        allok=dict.fromkeys(('position','heading','still','clear','link','panel','confirmation'),True)
        self.assertTrue(hold.review(allok)['eligible'])
        for name in allok:
            flags=dict(allok);flags[name]=False
            self.assertFalse(hold.review(flags)['eligible'])
        self.assertFalse(hold.review(dict(allok,position=1))['eligible'])
        self.assertEqual(list(inspect.signature(hold.review).parameters),['flags'])
