import unittest
from s2r_rgb import labels as m
class Matrix(unittest.TestCase):
    def test_missing(self):
        self.assertTrue(callable(m.dual))
        a=dict(camera='video0',obstacle=False);b=dict(camera='video2',obstacle=False)
        self.assertIsNone(m.dual([a,b],'clear'))
        self.assertIsNone(m.dual([a],'obstacle'))
        self.assertIsNone(m.dual([a,a],'obstacle'))
        self.assertFalse(m.dual([a,b],'obstacle'))
        self.assertTrue(m.dual([dict(a,occupied=True),dict(b,occupied=None)],'occupied'))
        self.assertIsNone(m.dual([dict(a,occupied=False),dict(b,occupied=None)],'occupied'))
        self.assertFalse(m.dual([dict(a,clear=True),dict(b,clear=False)],'clear'))
        self.assertFalse(m.dual([dict(a,gt_clear=True),dict(b,gt_clear=False)],"gt_clear"))
    def test_association(self):
        self.assertTrue(callable(m.link))
        b=[1,1,11,11]
        self.assertEqual(m.link(b,[[1,1,6,11]]),0)
        self.assertIsNone(m.link(b,[[1,1,5,11]]))
        self.assertIsNone(m.link(b,[]))
    def test_invalid_is_not_detection(self):
        self.assertTrue(callable(m.grade))
        rec=dict(near=1,uncertain=0,alarm=True,obstacle=False,verdict='invalid')
        r=m.grade([rec])
        self.assertEqual(r['alarm'],1)
        self.assertEqual(r['verdict']['invalid'],1)
        self.assertEqual(r['verdict']['near'],0)
