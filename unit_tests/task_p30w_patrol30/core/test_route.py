import unittest,math
from patrol30 import route
class Route(unittest.TestCase):
    def setUp(self):
        self.scene=dict(size=[10,8],boxes=[[4,2,6,6,1]])
    def test_turn(self):
        a=route.path(self.scene,[2,4],[8,4])
        self.assertGreater(len(a),2)
        self.assertEqual(a[0],[2,4])
        self.assertEqual(a[-1],[8,4])
        for p,q in zip(a,a[1:]):
            for i in range(201):
                x,y=[l+(h-l)*i/200 for l,h in zip(p,q)]
                self.assertGreaterEqual(math.hypot(max(4-x,0,x-6),max(2-y,0,y-6)),.799999)
    def test_none(self):
        self.scene['boxes']=[[4,0,6,8,1]]
        with self.assertRaises(ValueError):route.path(self.scene,[2,4],[8,4])
    def test_straight(self):
        self.assertEqual(len(route.path(self.scene,[2,1],[8,1])),2)
    def test_in_wall(self):
        with self.assertRaises(ValueError):route.path(self.scene,[2,1],[5,5])
