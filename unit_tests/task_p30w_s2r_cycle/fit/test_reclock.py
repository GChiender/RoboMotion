import unittest
import numpy as np
from s2r_cycle import reclock as c

class Reclock(unittest.TestCase):
    def test_period(self):
        self.assertTrue(callable(c.schedule))
        u=np.r_[np.zeros(11),np.ones(120),np.zeros(84)]
        filtered, mask = c.schedule(u)
        crossings=np.flatnonzero(np.diff(filtered**2>.05))+1
        self.assertEqual(len(crossings),2)
        self.assertTrue(mask[crossings].all())
        self.assertEqual(np.flatnonzero(mask)[:4].tolist(),[0,2,4,6])
        self.assertTrue(np.all(np.isin(np.diff(np.flatnonzero(mask)),[1,2])))
        u[133:]=-1.
        v,m=c.schedule(u)
        np.testing.assert_array_equal(v[:133],filtered[:133])
        np.testing.assert_array_equal(m[:133],mask[:133])
    def test_actuator_separation(self):
        self.assertTrue(callable(c.held))
        sequence=np.vstack([np.ones(4)*8,np.zeros(4)])
        self.assertTrue((c.held(sequence,2,1,0)==[[1]*4,[2]*4]).all())
        self.assertTrue((c.held(sequence,2,1,8)==2).all())
    def test_rate_precondition(self):
        self.assertTrue(callable(c.schedule))
        for v in ([float('nan')],[1.01]):
            with self.assertRaises(ValueError):c.schedule(np.array(v))
    def test_no_clock_drift(self):
        q=np.arange(121,dtype=np.int64)*20_000_000
        raw={'cmd_board_ns':q,'cmd':np.zeros((len(q),3))}
        self.assertTrue(callable(getattr(c,'Reclocked',None)))
        w=c.Reclocked(raw,q[:100],c.BASE)
        for i in range(100):
            w.step(None)
            self.assertAlmostEqual(w.data.time,1.6+(i+1)*.02,places=8)
        self.assertEqual(len(w.targets),200)
