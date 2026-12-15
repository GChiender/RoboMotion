import unittest
import numpy as np
import closed_refine as cr


class RefineClock(unittest.TestCase):
    def test_timing(self):
        t0=1797054584122432881
        end=t0+560000
        events=np.array([t0-1,t0,t0+100,t0+500000,t0+500000,end,end+1],dtype=np.int64)
        a=cr.mesh(t0,end,125000,events)
        np.testing.assert_array_equal(a-t0,[0,100,125000,250000,375000,500000,560000])
        for h in (0,125001,1000000,125000.):
            self.assertRaises(ValueError,cr.mesh,t0,end,h,events)
        self.assertRaises(ValueError,cr.mesh,t0,t0,125000,events)
        self.assertRaises(ValueError,cr.mesh,t0,end,125000,events.astype(float))

    def test_masked_and_timing(self):
        c=cr.tc.load_case(cr.tc.CASES[1])
        end=c['t0']+40*cr.MS
        a,b=cr.integrate(c,'base',125000,end)
        self.assertLessEqual(np.diff(b['t_ns']).max(),125000)
        contaminated=dict(c)
        for field in ('q','dq','gravity','prior','actual','omega'):
            contaminated[field]=c[field].copy()
            contaminated[field][c['warm']:]=42
        raw,sim=cr.integrate(contaminated,'base',125000,end)
        np.testing.assert_array_equal(raw['mit'],a['mit'])
        np.testing.assert_array_equal(sim['q'],b['q'])
        self.assertEqual(cr.dyn.STEP_NS,500000)
        self.assertIs(cr.dyn.np,np)
        self.assertIs(cr.s.np,np)
        self.assertRaises(ValueError,cr.integrate,c,'half',125000,end)
        self.assertRaises(ValueError,cr.integrate,c,'base',0,end)

    def test_baseline(self):
        c=cr.tc.load_case(cr.tc.CASES[2])
        end=c['t0']+40*cr.MS
        orig,trace=cr.sg.simulate(c,'mid',end)
        v,sim=cr.integrate(c,'mid',500000,end)
        self.assertIn('mit',v)
        np.testing.assert_array_equal(v['mit'],orig['cmd'])
        for key in trace:
            np.testing.assert_array_equal(sim[key],trace[key])

    def test_clock_arms(self):
        c=cr.tc.load_case(cr.tc.CASES[2])
        end=c['switch']+11*cr.MS
        common=cr.clock(c,'mid',250000,end)
        for tag in ('base','lag'):
            np.testing.assert_array_equal(common,cr.clock(c,tag,250000,end))
        native=cr.clock(c,'native',250000,end)
        np.testing.assert_array_equal(np.setdiff1d(common,native),[c['switch']+6*cr.MS])
        self.assertIn(c['switch']+4_500_000,native)
        self.assertIn(c['switch']+4_000_000,native)
        self.assertFalse(len(np.setdiff1d(native,common)))
