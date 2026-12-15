import unittest
import numpy as np
from s2r_response.cycle_math import split,peak,drift

class Power(unittest.TestCase):
    t=np.arange(500)[:,None]/50.
    x=np.cos(4*np.pi*t)
    def test_dc(self):
        self.assertAlmostEqual(split(self.x,self.x+3)[0,0],9.)
    def test_nyquist(self):
        y=(-1.)**np.arange(500)[:,None]
        self.assertAlmostEqual(split(y,3*y)[1,0],4.)
    def test_band_edge_envelope(self):
        a=np.sin(3*np.pi*self.t)
        p=split(a,3*a)
        self.assertAlmostEqual(p[6,0],2.)
        self.assertAlmostEqual(p.sum(),2.)
    def test_quarter_cycle(self):
        p=split(self.x,np.sin(4*np.pi*self.t))
        self.assertAlmostEqual(p[7,0],1.)
        self.assertAlmostEqual(p.sum(),1.)
    def test_different_freq(self):
        p=split(self.x,np.cos(4.2*np.pi*self.t))
        self.assertAlmostEqual(p[7,0],1.)
        self.assertAlmostEqual(p[6,0],0.)
    def test_random(self):
        rng=np.random.default_rng(27015)
        for n in (201,202):
            x,y=rng.normal(size=(2,n,19))
            values=split(x,y)
            self.assertTrue((values>=0).all())
            np.testing.assert_allclose(values.sum(0),np.mean((x-y)**2,axis=0),atol=1e-12,rtol=0)
    def test_bad_signals(self):
        for bad in (self.x[:-1],self.x*np.nan,self.x.ravel()):
            with self.assertRaises(ValueError):split(self.x,bad)
    def test_frequency(self):
        x=np.c_[self.x,3*self.x,-self.x]
        self.assertIsNotNone(peak(x))
        self.assertAlmostEqual(peak(x),2.,delta=.005)
    def test_no_energy(self):
        self.assertIsNone(peak(np.ones((300,4))))
        self.assertIsNone(drift(np.ones((300,4)),np.ones((300,4)),2.))
    def test_phase_drift(self):
        for df in (.08,-.08):
            d=drift(self.x,np.cos((2+df)*2*np.pi*self.t),2.)
            self.assertIsNotNone(d)
            self.assertAlmostEqual(d['drift_hz'],df,delta=.003)


class Time(unittest.TestCase):
    def test_initial(self):
        from s2r_response.cycle import checked
        self.assertEqual(list(checked(np.arange(5)*20_000_000)),[False,True,True,True,True])
    def test_gap(self):
        from s2r_response.cycle import checked
        with self.assertRaises(ValueError):checked(np.array([0,20,60,80])*1_000_000)
class PhaseTerms(unittest.TestCase):
    t=np.arange(500)[:,None]/50.
    q=2*np.pi*t
    def terms(self,x,y,f):
        from s2r_response.cycle_math import partition
        r=partition(x,y,(1.5,2.75),f)
        self.assertAlmostEqual(sum(r.values()),split(x,y)[7].mean())
        return r
    def test_angular_offset(self):
        r=self.terms(np.cos(2*self.q),np.sin(2*self.q),0)
        self.assertAlmostEqual(r['offset'],1.)
    def test_progression(self):
        r=self.terms(np.cos(2*self.q),np.cos(2.1*self.q),.1)
        self.assertAlmostEqual(r['frequency'],1.)
    def test_across_axes(self):
        x=np.cos(2*self.q)
        r=self.terms(np.c_[x,x],np.c_[x,-x],0)
        self.assertAlmostEqual(r['across_axes'],1.)
    def test_signed(self):
        x=np.cos(2*self.q)
        r=self.terms(x,x,.1)
        self.assertAlmostEqual(r['frequency'],-1.)
        self.assertAlmostEqual(r['dispersed'],1.)

if __name__=='__main__':unittest.main()
