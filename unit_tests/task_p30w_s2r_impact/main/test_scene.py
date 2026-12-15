import unittest
from s2r_impact.scene import cross
class Scene(unittest.TestCase):
    def point(self,t,kind='sudden'):
        return cross(dict(target=kind!='empty',kind=kind,side=1,start=120,distance=1,anchor=[2,1,0]),(3,0,0),t+120)
    def test_frozen(self):
        self.assertEqual(self.point(720),(3,1))
        self.assertEqual(self.point(3260),(3,1))
    def test_first(self):
        self.assertIsNone(self.point(-1,'lead'))
        self.assertAlmostEqual(self.point(0,'lead')[1],-.12)
        self.assertIsNotNone(self.point(1839,'lead'))
        self.assertIsNone(self.point(1840,'lead'))
    def test_second(self):
        self.assertIsNone(self.point(2539))
        self.assertAlmostEqual(self.point(2540,'lead')[1],2.12)
        self.assertIsNone(self.point(4380,'lead'))
    def test_fringe(self):
        self.assertIsNone(self.point(600,'fringe'))
        self.assertAlmostEqual(self.point(0,'fringe')[1],.04)
    def test_empty(self):
        self.assertIsNone(self.point(0,'empty'))
