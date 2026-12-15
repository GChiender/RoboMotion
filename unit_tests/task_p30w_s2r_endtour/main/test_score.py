from unittest import TestCase
from s2r_endtour import score
class Evidence(TestCase):
    def test_time(self):
        self.assertFalse(score.budget(492600,900000)['dispatch'])
        self.assertTrue(score.budget(492600,1200000)['dispatch'])
        self.assertTrue(score.budget(443400,900000)['dispatch'])
        self.assertFalse(score.budget(443600,900000)['dispatch'])
    def test_suites(self):
        self.assertEqual(len(set(score.SUITE)),35)
        self.assertEqual(len([s for s in score.SUITE if s[0]=='full']),32)
    def test_ordinal(self):
        self.assertEqual(score.classify(1,True,'complete'),'deferred')
        self.assertEqual(score.classify(2,False,'complete'),'complete')
        self.assertEqual(score.classify(1,False,'image_deadline'),'image_deadline')
        for v in [(1,False,'complete'),(2,True,'complete'),(1,True,'image_deadline'),(2,False,'image_deadline')]:
            with self.assertRaises(ValueError):score.classify(*v)
