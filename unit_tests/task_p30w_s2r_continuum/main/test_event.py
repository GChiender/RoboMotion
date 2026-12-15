from s2r_continuum.pipeline import HostReady
from concurrent.futures import ThreadPoolExecutor
import unittest

class HostSync(unittest.TestCase):
    def test_late(self):
        with self.assertRaises(TimeoutError):HostReady().wait(.001)
    def test_one_release(self):
        event=HostReady()
        event.publish()
        with self.assertRaises(RuntimeError):event.publish()
    def test_acknowledge(self):
        event=HostReady()
        with ThreadPoolExecutor(1) as worker:
            run=worker.submit(event.wait)
            event.publish()
            self.assertTrue(run.result(timeout=1))
    def test_failed(self):
        event=HostReady()
        event.reject()
        with self.assertRaises(RuntimeError):event.wait(0)
    def test_cannot_reopen(self):
        event=HostReady()
        event.reject()
        with self.assertRaises(RuntimeError):event.publish()
