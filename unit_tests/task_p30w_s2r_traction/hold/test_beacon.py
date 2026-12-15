import unittest

class BeaconCheck(unittest.TestCase):
    def test_alignment_expiration(self):
        from s2r_traction.hold_beacon import Check
        x=Check()
        for t in range(0,100,20):
            self.assertIsNone(x.observe(t,(t/100.,0.),None))
        self.assertIsNone(x.observe(100,(1.,0.),(0,.02,0.)))
        self.assertIsNone(x.observe(200,(2.,0.),None))
        self.assertEqual(x.observe(220,(2.2,0.),None),'anchor_stale')

    def test_mismatch(self):
        from s2r_traction.hold_beacon import Check
        x=Check()
        x.observe(0,(0.,0.),None)
        self.assertEqual(x.observe(100,(0.,0.),(0,.0201,0.)),'anchor_disagreement')
