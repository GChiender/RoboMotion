import unittest
from s2r_coast import patrol

class Patrol(unittest.TestCase):
    def test_nominal(self):
        v=patrol.run('T704','nominal')
        self.assertEqual((v['status'],v['panels'],v['device']),('COMPLETED',3,False))
        self.assertFalse(v['approved'])
    def test_failed_link(self):
        v=patrol.run('F01','link')
        self.assertEqual((v['status'],v['panels'],v['device']),('REVIEW',0,False))
        self.assertFalse(v['approved'])
    def test_invalid(self):
        for k in [('../F01','link'),('T733','nominal'),('F01','live')]:
            with self.assertRaises(ValueError):patrol.run(*k)
