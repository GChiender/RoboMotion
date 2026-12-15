import unittest

class Denominator(unittest.TestCase):
    def test_no_observations(self):
        from s2r_traction.hold_review import issues
        result=issues([])
        self.assertIsNone(result['false_over_accepted'])
        self.assertIsNone(result['rejected_over_valid'])

    def test_separate_protocol(self):
        from s2r_traction.hold_review import issues
        events=['valid']*3+['false_accept','correct_reject','protocol_refused','false_reject']
        result=issues([dict(verdict=k) for k in events])
        self.assertEqual(result['false_over_accepted'],.25)
        self.assertEqual(result['rejected_over_valid'],.25)
        self.assertEqual(result['protocol_rejected'],1)
        self.assertEqual(result['rejected'],3)
        self.assertEqual(result['valid_offers'],4)
        self.assertEqual(result['invalid_offers'],2)

    def test_missing_stamp(self):
        from s2r_traction.hold_beacon import Check
        for packet in [(201,0.,0.),(50,0.,0.),(0,float('nan'),0.)]:
            x=Check()
            x.observe(0,(0.,0.),None)
            self.assertEqual(x.observe(100,(0.,0.),packet),'anchor_invalid')
