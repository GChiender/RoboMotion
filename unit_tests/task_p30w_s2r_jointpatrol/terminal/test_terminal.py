import unittest
import numpy as np
from s2r_jointpatrol import terminal as t


class TerminalEvidence(unittest.TestCase):
    def test_spanning_two_actions_and_end(self):
        s=np.array([20,21,21,22,22,22,23,23,23,23,23])
        u=np.zeros((11,3));u[[1,2,3],0]=.1
        self.assertEqual(t.window(u,s,23),(4,11))
        self.assertEqual(t.window(u,s),(4,11))
        with self.assertRaises(ValueError):t.window(u,s,24)
        u[8,0]=.1
        with self.assertRaises(ValueError):t.window(u,s,25)

    def test_drift_is_not_total_excursion(self):
        y=np.deg2rad([-179.9,179.9,179.8,179.85,179.7])
        out=t.drift(y,0,4)
        self.assertAlmostEqual(out['signed_deg'],-.4)
        self.assertAlmostEqual(out['reverse_deg'],.05)
        self.assertEqual(out['reverse_ticks'],1)
        self.assertEqual(t.drift(-y,1,2)['reverse_ticks'],0)
        with self.assertRaises(ValueError):t.drift(y,1,5)

    def test_signed_photo_binding(self):
        one=dict(id='a',index=7,ms=2400,accepted=True)
        self.assertEqual(t.consumed('a',7,1000,[one]),2400)
        self.assertIsNone(t.consumed('b',8,2600,[one]))
        with self.assertRaises(ValueError):t.consumed('a',7,2600,[one])
        with self.assertRaises(ValueError):t.consumed('a',8,1100,[one])
        with self.assertRaises(ValueError):t.consumed('a',7,1100,[one,one])


class Boundaries(unittest.TestCase):
    def test_absolute_and_relative_different(self):
        self.assertEqual(t.absolute(40,4,4.6,.40),'ok')
        self.assertEqual(t.absolute(40,4,4.7,.40),'angle_pad')
        self.assertEqual(t.absolute(40,4,5.1,.01),'angle')
        self.assertEqual(t.absolute(79,2,.1,.1),'position_pad')
        with self.assertRaises(ValueError):t.absolute(10,-1,0,0)

    def test_monitor_wrap_and_two_pads(self):
        x=t.relative(np.deg2rad(179),np.deg2rad(-177),.3,.4)
        self.assertAlmostEqual(x['change_deg'],4)
        self.assertAlmostEqual(x['bound_deg'],4.7)
        with self.assertRaises(ValueError):t.relative(0,np.nan,.3,.2)
