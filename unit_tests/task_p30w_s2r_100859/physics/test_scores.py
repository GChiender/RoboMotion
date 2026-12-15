import unittest
from score_case import candidate
class Score(unittest.TestCase):
    def test_holdout(self):
        with self.assertRaises(ValueError):
            candidate([dict(name='a',clock='1',group=0,rank=[0,3]),dict(name='b',clock='1',group=1,rank=[0,1])])
    def test_clock(self):
        with self.assertRaises(ValueError):
            candidate([dict(name='a',clock='1',group=0,rank=[0,3]),dict(name='b',clock='2',group=0,rank=[0,1])])
    def test_fall_penalty(self):
        win=candidate([dict(name='a',clock='1',group=0,rank=[0,3]),dict(name='b',clock='1',group=0,rank=[1,1])])
        self.assertEqual(win['name'],'a')
