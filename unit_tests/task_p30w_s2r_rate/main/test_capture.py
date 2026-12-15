import unittest
from s2r_rate.capture import rejected
class Capture(unittest.TestCase):
    def test_empty(self):
        doc=dict(fault='camera_stuck',checks=[],restarts=[],issue=None,hit=None)
        self.assertTrue(rejected(doc))
        for key,val in [('fault',None),('issue','missing'),('checks',[1]),('restarts',[1]),('hit',0)]:
            with self.subTest(key=key):self.assertFalse(rejected({**doc,key:val}))
