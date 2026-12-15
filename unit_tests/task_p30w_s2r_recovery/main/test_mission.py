import unittest
from s2r_recovery.mission import request, classify

class Mission(unittest.TestCase):
    def test_existing(self):
        self.assertEqual(request('K209'), 'K209')
        self.assertEqual(request('K212'), 'K212')
    def test_bad_site(self):
        for s in ('../K201','K200','K213','K201/','P04',None):
            with self.assertRaises(ValueError):
                request(s)
    def test_refuse_overlap(self):
        self.assertEqual(classify(dict(strict=1,no_occupied_permit=0,occupied_permits=2)),3)
    def test_failure(self):
        self.assertEqual(classify(dict(strict=0,no_occupied_permit=0,occupied_permits=0)),3)
    def test_pass(self):
        self.assertEqual(classify(dict(strict=1,no_occupied_permit=1,occupied_permits=0)),0)
    def test_inconsistent(self):
        with self.assertRaises(ValueError):
            classify(dict(strict=1,no_occupied_permit=1,occupied_permits=1))
