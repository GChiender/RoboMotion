from unittest import TestCase
from s2r_vantage import ingress as m

class Ingress(TestCase):
    def test_capped(self):
        pair=[dict(host_ns=12,dequeue_ns=4,stamp_ns=6),dict(host_ns=11,dequeue_ns=1,stamp_ns=7)]
        self.assertEqual(m.arrival(pair,0),12)
        self.assertEqual(m.arrival(pair,3),10)
        self.assertEqual(m.arrival(pair,8),10)
        with self.assertRaises(ValueError):m.arrival(pair[:1],1)

    def test_order(self):
        self.assertEqual(m.finish([10,8,20],[3,2,1]),[13,15,21])
        with self.assertRaises(ValueError):m.finish([1],[2,3])
        with self.assertRaises(ValueError):m.finish([1],[-1])

    def test_deadline(self):
        self.assertEqual(m.budget(0,5,250000000-5),0)
        self.assertEqual(m.budget(0,5,250000000-4),-1)
