import unittest
from s2r_interleave.scan import jitter
from s2r_interleave.clock import project
class Offset(unittest.TestCase):
    def test_equivalence(self):
        frames=[(7+i,i*60_000_000-2,i*60_000_000,i*60_000_000+2,1,i*60_000_000+11,0,1,2) for i in range(30)]
        costs=[250000000,13,130000000]
        for i,x in enumerate(jitter('demo',frames,costs)):
            a=list(project(frames,costs[i:]+costs[:i]))
            self.assertEqual(x['offset'],i)
            self.assertEqual(x['late'],sum(z['late'] for z in a))
            self.assertEqual(x['min_ns'],min(z['slack_ns'] for z in a))
