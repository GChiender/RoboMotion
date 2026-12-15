import unittest
from s2r_recovery.validate import acknowledgements

class Receipts(unittest.TestCase):
    def test_failed(self):
        record=dict(replies=[dict(ms=30200,accepted=False,index=0)],events=[dict(ms=30200,status='REVIEW')])
        self.assertEqual(acknowledgements(record),[])
    def test_unmatched(self):
        with self.assertRaises(ValueError):acknowledgements(dict(replies=[dict(ms=40,accepted=False,index=0)],events=[]))
