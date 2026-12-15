import unittest
from unittest.mock import Mock
from s2r_linkbudget.speed_barrier import wait_if_crop

class Barrier(unittest.TestCase):
    def test_primary_never_blocks(self):
        m=Mock()
        wait_if_crop(object(),object(),m)
        m.wait.assert_not_called()
    def test_secondary_waits(self):
        a=object();m=Mock()
        wait_if_crop(a,a,m)
        m.wait.assert_called_once_with(2)
    def test_stale_pair(self):
        a=object();m=Mock()
        m.wait.return_value=False
        with self.assertRaises(TimeoutError):wait_if_crop(a,a,m)
