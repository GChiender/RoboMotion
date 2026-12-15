from unittest import TestCase
from atlas import render,route
class Charts(TestCase):
    def test_coordinates(self):
        self.assertEqual(route([[1,2],[2,3]],5),'1.000,3.000 2.000,2.000')
    def test_empty(self):
        svg=render(dict(size=[12,8],boxes=[],points=[[1,2],[2,3],[4,5]],start=[3,3]),{},None)
        self.assertIn('<svg',svg)
        self.assertIn('返',svg)
        self.assertNotIn('<polyline',svg)
