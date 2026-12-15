import unittest
from s2r_rate.flow import pipeline
M=1000000

class Pipeline(unittest.TestCase):
    def test_order(self):
        actual=list(pipeline([(0,79*M),(32*M,20*M)],2,4*M))
        self.assertEqual([x[-1] for x in actual],[83*M,103*M])

    def test_order_received(self):
        # Same transport preserves frame order even if receipt estimates cross.
        self.assertEqual(list(pipeline([(50*M,30*M),(45*M,10*M)],2,1))[1][1],50*M)
    def test_no_slot(self):
        for n in (0,False,5,1.0):
            with self.assertRaises(ValueError):
                list(pipeline([(1,1)],n,1))
    def test_inputs(self):
        for args in [([(0,1)],2,-1), ([(1,False)],1,0), ([(0,0)],1,0), ([(1.,2)],1,0), ([],1,1)]:
            with self.assertRaises(ValueError):
                list(pipeline(*args))
    def test_congestion(self):
        result=list(pipeline([(0,100*M),(10*M,55*M),(25*M,90*M)],2,4*M))
        self.assertEqual(result[-1],(1,65*M,155*M,159*M))
    def test_serial_tail(self):
        result=list(pipeline([(0,100*M),(10*M,55*M),(25*M,90*M)],2,40*M))
        self.assertEqual([x[-1] for x in result],[140*M,180*M,220*M])
    def test_equal(self):
        self.assertEqual(list(pipeline([(0,20*M),(20*M,20*M)],1,0))[-1][-1],40*M)
