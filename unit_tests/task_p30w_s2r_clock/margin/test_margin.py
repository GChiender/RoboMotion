import inspect,unittest
from s2r_clock import margin as m

class Eligibility(unittest.TestCase):
    def setUp(self):
        self.obs=dict(position=True,heading=True,estimate_deg=4.1,fit_deg=4.2,pad_deg=.35,age_ms=100)
        self.a=dict(run='M1',source='synthetic_only',limit_deg=.6,issued_ms=0,expires_ms=1000)
    def use(self,assumption='default',**kwargs):
        return m.assess('M1',1000,1000,dict(self.obs,**kwargs),self.a if assumption=='default' else assumption)
    def test_closed(self):
        for v in [None,{},dict(self.a,limit_deg=.1),dict(self.a,source='hardware'),dict(self.a,run='other'),
                  dict(self.a,expires_ms=999),dict(self.a,issued_ms=1001),dict(self.a,limit_deg=float('nan'))]:
            self.assertFalse(self.use(v)['current'])
        self.assertFalse(m.assess('M1',1000,1000,self.obs)['current'])
    def test_edge(self):
        self.assertTrue(self.use()['current'])
        self.assertFalse(self.use()['both'])
        self.assertFalse(self.use(estimate_deg=4.4)['current'])
        self.assertTrue(self.use(estimate_deg=4.399)['current'])
        self.assertTrue(self.use(fit_deg=4.)['both'])
    def test_prior_veto(self):
        for k in ['position','heading']:
            self.assertFalse(self.use(**{k:False})['current'])
        self.assertFalse(m.assess('M1',1000,980,self.obs,self.a)['current'])
        self.assertFalse(self.use(estimate_deg=float('nan'))['current'])
        self.assertFalse(self.use(age_ms=160)['current'])
    def test_only_observations(self):
        self.assertEqual(tuple(inspect.signature(m.assess).parameters),
                       ('run','now','stamp','observation','assumption'))
