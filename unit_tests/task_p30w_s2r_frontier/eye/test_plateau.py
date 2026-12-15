from test_event import unittest,M,feed,photo
from s2r_frontier.eye_gate import Watched,Recovery
from dataclasses import replace


class Plateau(unittest.TestCase):
    def test_repeated_frame_not_anchor(self):
        g=feed(Recovery(),end=595)
        g.pair(600*M,replace(photo(600),digest=photo(500).digest))
        self.assertIsNone(g.prev)

    def test_frozen(self):
        g=Watched()
        for i in range(0,505,5):g.sample(i*M,i*M,(i%7)*.001)
        for i in range(505,525,5):g.sample(i*M,i*M,.008)
        self.assertIsNotNone(g.q)
        g.sample(525*M,525*M,.008)
        self.assertIsNone(g.q)
        g.sample(530*M,530*M,.008)
        self.assertIsNone(g.q)
        g.sample(535*M,535*M,.009)
        self.assertEqual(g.q,535*M)
