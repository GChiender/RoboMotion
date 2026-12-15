import unittest
from s2r_interleave.overlap import clock

class Timing(unittest.TestCase):
    def test_relative(self):
        self.assertEqual(clock([500,612,680],10),list(range(-800000000,0,100000000))+[0,112,180])

from s2r_interleave.overlap import Order

class Turns(unittest.TestCase):
    def test_missing(self):
        with self.assertRaises(TimeoutError):
            Order().enter(1,timeout=0)

    def test_never_overtake(self):
        import threading
        events=[]
        arrived=threading.Event()
        turns=Order()
        def later():
            arrived.set()
            turns.enter(1)
            events.append(1)
            turns.leave(1)
        thread=threading.Thread(target=later)
        thread.start()
        self.assertTrue(arrived.wait(1))
        turns.enter(0)
        events.append(0)
        turns.leave(0)
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(events,[0,1])

    def test_repeat(self):
        gate=Order()
        gate.enter(0)
        with self.assertRaises(ValueError):gate.enter(0)
        gate.leave(0)
        with self.assertRaises(ValueError):gate.enter(0)

    def test_no_unowned_release(self):
        gate=Order()
        with self.assertRaises(ValueError):gate.leave(0)

    def test_no_ambiguous_clock(self):
        for rows in ([],[0,0],[1,0],[.3,.9],[True,2]):
            with self.assertRaises(ValueError):
                clock(rows,15)

    def test_saturation(self):
        self.assertEqual(clock([1,240],0)[8:],[0,0])
