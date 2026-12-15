import unittest
from s2r_interleave.overlap_check import concurrency

class Sharing(unittest.TestCase):
    def test_committed_overlap(self):
        self.assertEqual(concurrency([(0,10),(9,15),(11,18)]),5)

    def test_half_open(self):
        self.assertEqual(concurrency([(8,15),(0,8)]),0)

    def test_disallow_third(self):
        with self.assertRaises(ValueError):concurrency([(1,4),(2,5),(2,3)])

    def test_degenerate(self):
        for pair in [(1,1),(.5,3),(True,4),(3,2)]:
            with self.assertRaises(ValueError):concurrency([pair])

from s2r_interleave.overlap_check import chain

class Clocks(unittest.TestCase):
    def test_preceding_submit(self):
        with self.assertRaises(ValueError):chain(12,11,13,15,16,21)

    def test_negative_warm(self):
        self.assertEqual(chain(-24,-21,-20,-10,-8,-4),dict(
            service_ns=16,wait_ns=1,latency_ns=17,due_latency_ns=20))

    def test_invalid_time(self):
        for row in [(1,2,2,3,2,4),(0,0,0,0,0,1),(0,0,1,2,3,3),(0,True,1,3,3,5)]:
            with self.assertRaises(ValueError):chain(*row)

class Trace(unittest.TestCase):
    def test_actual_reject_overtaking(self):
        from s2r_interleave.overlap_score import read,score,OLD
        from pathlib import Path
        path=Path(__file__).parent/'run/overlap15.csv'
        observed=read(path)
        original=read(OLD/'正式/逐对.csv')[:584]
        due=[int(r['due_ns']) for r in observed]
        self.assertEqual(score('overlap15',observed,due,original)[0]['match'],1152)
        observed[9]['order']='8'
        with self.assertRaisesRegex(ValueError,'ordering'):
            score('overlap15',observed,due,original)

    def test_altered_vote(self):
        from s2r_interleave.overlap_score import read,score,OLD
        from pathlib import Path
        observed=read(Path(__file__).parent/'run/overlap15.csv')
        original=read(OLD/'正式/逐对.csv')[:584]
        due=[int(r['due_ns']) for r in observed]
        observed[9]['terminal2']='0'*64
        result,failures=score('overlap15',observed,due,original)
        self.assertEqual(result['match'],1151)
        self.assertEqual((len(failures),failures[0]['seq']),(1,4474))
