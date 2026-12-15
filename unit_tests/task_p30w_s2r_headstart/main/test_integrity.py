import unittest
from s2r_headstart.integrity import valid
class Audit(unittest.TestCase):
    def setUp(self):
        self.item=dict(due_ns=100,submit_ns=101,begin_ns=102,decoded_ns=110,resume_ns=118,primary_ns=120,
               feature_ns=125,finish_ns=131,rear_due_ns=100,rear_start_ns=102,rear_decode_ns=104,
               rear_end_ns=105,front_due_ns=80,front_start_ns=81,front_decode_ns=82,front_end_ns=86)
    def test_good(self):
        self.assertTrue(valid(self.item,(100,80),117))
    def test_early(self):
        self.assertFalse(valid(dict(self.item,front_start_ns=79),(100,80)))
        self.assertFalse(valid(dict(self.item,submit_ns=99),(100,80)))
    def test_gpu(self):
        self.assertFalse(valid(self.item,(100,80),119))
        self.assertFalse(valid(dict(self.item,rear_end_ns=115),(100,80)))
    def test_wrong_orientation(self):
        self.assertFalse(valid(self.item,(80,100)))
    def test_masked_delay(self):
        self.assertFalse(valid(dict(self.item,due_ns=103),(100,80)))
