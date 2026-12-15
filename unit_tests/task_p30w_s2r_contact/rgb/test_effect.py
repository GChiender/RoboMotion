import unittest
from s2r_contact.rgb_effect import pieces,burden
class Effect(unittest.TestCase):
    def test_time(self):
        f=[dict(raw_estimate_ns=110,host_ns=360,dequ=180),dict(raw_estimate_ns=90,host_ns=210,dequ=80)]
        r=dict(base=2000,origin=100,due=[2260,2110],arr=[2262,2117],end=[2274,2144],
               infer=2280,early=2290,done=2310)
        row=pieces(10,2,f,r)
        self.assertEqual(sum(row.values()),402)
        self.assertEqual(row['transit_est_ns'],70)
        self.assertEqual(row['capture_skew_ns'],20)
        self.assertEqual(burden(row,400),2)
        self.assertEqual(burden(row,400,['transit_est_ns']),0)
    def test_mixed_origins(self):
        f=[dict(raw_estimate_ns=110,host_ns=360,dequ=270),dict(raw_estimate_ns=90,host_ns=210,dequ=80)]
        r=dict(base=2000,origin=100,due=[2260,2110],arr=[2262,2117],end=[2274,2144],
               infer=2280,early=2290,done=2310)
        with self.assertRaises(ValueError):pieces(10,2,f,r)
