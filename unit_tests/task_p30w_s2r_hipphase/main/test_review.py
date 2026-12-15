import unittest
from s2r_hipphase.audit import timeline
class TestReceipt(unittest.TestCase):
    def fixture(self):
        r=dict(ms=0,version=0,reading='open')
        a=dict(ready=120,captured=0,revision=0,word='open',still=True,reason='observing',count=1,decision='hold',span_ms=0,version=0)
        return r,a
    def test_receipt(self):
        r,a=self.fixture()
        self.assertEqual(timeline(0,'normal',120,r,a),120)
    def test_early(self):
        r,a=self.fixture();a['ready']=100
        with self.assertRaises(ValueError):timeline(0,'normal',120,r,a)
    def test_changed(self):
        r,a=self.fixture();a['word']='closed'
        with self.assertRaises(ValueError):timeline(0,'normal',120,r,a)
    def test_version(self):
        r,a=self.fixture();a['revision']=1
        with self.assertRaises(ValueError):timeline(0,'normal',120,r,a)
    def test_stale(self):
        r,a=self.fixture();a['ready']=160
        with self.assertRaises(ValueError):timeline(0,'lag',120,r,a)
    def test_second(self):
        r,a=self.fixture()
        self.assertEqual(timeline(1,'retry',120,r,a),120)
