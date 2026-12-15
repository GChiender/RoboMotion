import unittest
from s2r_endtour.clock_inputs import arrived,stream,validate

class InputClock(unittest.TestCase):
    def test_split_ahead(self):
        self.assertEqual(arrived(1,3,5,3,9,1,8),(10,6))
        self.assertEqual(arrived(1,3,5,3,None,None,12),(12,12))
        self.assertEqual(arrived(3,4,6,9,7,None,16),(13,16))
    def test_floor_and_mapping(self):
        for value in [-1,False,0.]:
            with self.assertRaises(ValueError):arrived(1,3,1,6,value,None,10)
    def test_varying_exposure(self):
        # Three B intervals, two D phases. End on the third rear exposure
        # must keep the first sample strictly beyond it.
        b=[(30,36),(130,137),(250,258),(370,380)]
        d=[(7,3,5,None,None,2,5),(9,4,5,None,None,3,5)]
        a=stream(b,d,440)
        self.assertEqual([r['rear_ns'] for r in a],[0,222,440,682])
        self.assertEqual([r['dq_ns'] for r in a],[7,232,448,689])
        self.assertEqual([r['transfer_seq'] for r in a],[7,8,7,8])
    def test_validate_identity(self):
        expected=[dict(due=7,rear=5,front=7,jpeg=1),dict(due=18,rear=18,front=16,jpeg=2)]
        self.assertTrue(validate(expected,expected))
        for entry in [[],expected[:-1],expected[::-1],[dict(expected[0],rear=7,front=5),expected[1]],
                      [dict(expected[0],jpeg=2),expected[1]],[expected[0],dict(expected[1],front=5)]]:
            with self.assertRaises(ValueError):validate(expected,entry)
