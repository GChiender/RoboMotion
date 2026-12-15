from s2r_earlystop import routes_page
import unittest

class TestDisplay(unittest.TestCase):
    def test_review_priority(self):
        self.assertEqual(routes_page.verdict({'reason':'hold_timeout','passed':'0'}),'8 秒转复核')
        self.assertEqual(routes_page.verdict({'reason':'complete','passed':'0'}),'观察窗内恢复')
        self.assertEqual(routes_page.verdict({'reason':'geometry_outside_arrival','passed':'0'}),'到位复核失败')
        self.assertEqual(routes_page.verdict({'reason':'complete','passed':'1'}),'通过')
        with self.assertRaises(ValueError):routes_page.verdict({'reason':'hold_timeout','passed':'1'})
    def test_gap(self):
        self.assertEqual(routes_page.margin({'appearance_ms':'100','resume_ms':'4000'}),-80)
        self.assertIsNone(routes_page.margin({'appearance_ms':'100','resume_ms':''}))
