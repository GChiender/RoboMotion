from unittest import TestCase
from s2r_obstruction.settle import accept,todo,load
class Settle(TestCase):
    def test_evidence(self):
        self.assertFalse(accept([True]))
        self.assertFalse(accept([True,True]))
    def test_missed(self):
        self.assertFalse(accept([True,False,True]))
        self.assertFalse(accept([False,True,True]))
        self.assertTrue(accept([False,True,True,True]))
    def test_panel(self):
        self.assertEqual(len(set(todo(load()))),34)
