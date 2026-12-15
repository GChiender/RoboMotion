import unittest
from s2r_gapstudy.deadline import Receiver,polled,TICK
class Gaps(unittest.TestCase):
    def test_g1_only_next_packet(self):
        for name,limit in [('imu',10000000),('target',4000000),('state',4000000)]:
            g=Receiver(); g.accept(name,10,0);g.accept(name,10+limit,1)
            self.assertIsNone(g.check(2))
            g.accept(name,11+2*limit,2)
            self.assertEqual(g.check(2),('board',name,2))
    def test_g2_long_burst_between_ticks(self):
        g=Receiver();g.accept('imu',1,3);g.accept('imu',2,TICK+4)
        self.assertEqual(g.check(2*TICK),('rx','imu',TICK+4))
        self.assertFalse(polled(3,TICK+4))
    def test_g3_timeout_without_next(self):
        g=Receiver();g.accept('target',1,0);g.accept('state',1,1)
        self.assertIsNone(g.check(TICK))
        self.assertEqual(g.check(TICK+1),('rx','target',TICK+1))
        g.accept('target',5,TICK+2)
        self.assertEqual(g.check(TICK*3),('rx','target',TICK+1))
    def test_g4_invalid_input(self):
        for row in [('imu',2,0),('imu',1,1),('imu',0,2),('bad',3,2),('state',1,1.5)]:
            g=Receiver();g.accept('imu',1,1)
            with self.assertRaises(ValueError):g.accept(*row)
    def test_g5_strict_boundaries(self):
        self.assertFalse(polled(0,2*TICK))
        self.assertTrue(polled(0,2*TICK+1))
        g=Receiver();g.accept('imu',1,0);g.accept('imu',2,TICK)
        self.assertIsNone(g.check(TICK))
    def test_g6_no_retroactive_insert(self):
        g=Receiver();g.accept('imu',1,10);g.check(100)
        with self.assertRaises(ValueError):g.accept('state',2,99)
