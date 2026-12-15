import unittest
from s2r_clock import hold

class Broken(unittest.TestCase):
    def test_broken_clear(self):
        a=[(i*20,True) for i in range(101)];a[3]=None
        self.assertFalse(hold.continuous(2000,a))
    def test_broken_heartbeat(self):
        a=[(i*20,i*20) for i in range(101)];a[3]=7
        self.assertFalse(hold.connected(2000,a))
        self.assertFalse(hold.connected(None,a))
