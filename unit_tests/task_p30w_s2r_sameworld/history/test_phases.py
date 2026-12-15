from s2r_sameworld.history_phases import parts
import unittest

def sample():
    return dict(first0_alarm='0',first2_alarm='1',due_ns=10,rear_due_ns=11,
                front_due_ns=13,decoded_ns=14,resume_ns=16,primary_ns=19,
                initial0_ns=20,initial2_ns=24,finish_ns=30)

class Timings(unittest.TestCase):
    def test_front(self):
        self.assertEqual(parts(sample()),dict(sum=14,source=3,prep=1,wait=2,primary=3,lane=5,rest=6))
    def test_both_use_first(self):
        self.assertEqual(parts(dict(sample(),first0_alarm='1'))['sum'],10)
    def test_neither(self):
        self.assertIsNone(parts(dict(sample(),first2_alarm='0')))
    def test_inconsistent(self):
        with self.assertRaises(ValueError):parts(dict(sample(),rear_due_ns=17))
