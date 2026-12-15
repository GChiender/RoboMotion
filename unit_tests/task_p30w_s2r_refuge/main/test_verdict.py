import unittest
from s2r_refuge import audit

class Results(unittest.TestCase):
    def test_pair(self):
        self.assertEqual(audit.grade(dict(passed=1,target=1,episodes=0,holds=0,truncated=0,met_band=1),'avoid'),(1,'outside'))
        self.assertEqual(audit.grade(dict(passed=1,target=1,episodes=2,holds=1,truncated=0,met_band=1),'avoid'),(1,'settled'))
        self.assertEqual(audit.grade(dict(passed=1,target=0,episodes=0,holds=0,truncated=0,met_band=1),'avoid'),(1,'empty'))
    def test_failures(self):
        r=dict(passed=1,target=0,episodes=0,holds=0,truncated=0,met_band=1)
        for k,v in [('passed',0),('truncated',1),('holds',1),('met_band',0)]:
            self.assertEqual(audit.grade(dict(r,**{k:v}),'avoid'),(0,'review'))
        self.assertTrue(audit.grade(dict(r,met_band=0),'direct')[0])
    def test_prefix(self):
        self.assertEqual(audit.divergence([[1],[2]],[[1],[1]],20),20)
        self.assertRaises(ValueError,audit.divergence,[[1],[2]],[[2],[1]],20)
        self.assertRaises(ValueError,audit.divergence,[[1],[2]],[[1],[2]],20)
        self.assertEqual(audit.divergence([[1]],[[1]],None),None)
    def test_unsigned(self):
        r=dict(strict=0,signed=1)
        self.assertTrue(audit.photos(r,[dict(signed=1),dict(signed=0)]))
        self.assertFalse(audit.photos(dict(r,strict=1),[dict(signed=1),dict(signed=0)]))
        self.assertFalse(audit.photos(r,[dict(signed=0)]))
        self.assertTrue(audit.photos(dict(strict=1,signed=3),[dict(signed=1)]*3))
