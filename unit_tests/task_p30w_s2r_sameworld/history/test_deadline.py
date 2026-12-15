from s2r_sameworld.history_deadline import audit
import unittest

def event(**kwargs):
    return dict(dict(previous_ns=0,commit_ns=240_000_000,deadline_ns=240_000_000,late=0,slack_ns=0),**kwargs)

class Tick(unittest.TestCase):
    def test_equality_ok(self):
        self.assertEqual(audit(event()),(9,0b11111111100000000000))

    def test_one_ns_late(self):
        n,bits=audit(event(commit_ns=240_000_001,slack_ns=-1,late=1))
        self.assertEqual((n,bits&1),(10,1))

    def test_no_time_to_spare(self):
        self.assertEqual(audit(event(commit_ns=250_000_001,slack_ns=-10_000_001,late=1)),(20,2**20-1))

    def test_early(self):
        self.assertEqual(audit(event(commit_ns=230_000_000,slack_ns=10_000_000)),(0,0))

    def test_tampering(self):
        for item in (dict(deadline_ns=240_000_001),dict(slack_ns=1),dict(late=1),dict(previous_ns=20_000_000)):
            with self.subTest(item=item):
                with self.assertRaises(ValueError):audit(event(**item))
