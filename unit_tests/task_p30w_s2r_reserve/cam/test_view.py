from pathlib import Path
import unittest
from s2r_reserve.cam_view import render, payload

ROOT = Path(__file__).with_name('正式')


class TestView(unittest.TestCase):
    def test_offline(self):
        html=render(ROOT)
        self.assertEqual(html,render(ROOT))
        self.assertTrue(html.startswith('<!doctype html>'))
        for forbidden in ('https:', 'http:', 'file:', str(ROOT), 'fetch('):
            self.assertNotIn(forbidden,html)
        for k in ('段落','镜头','5%','滚动','相关','<svg'):
            self.assertIn(k,html)

    def test_keeps_rejected(self):
        data=payload(ROOT)
        self.assertEqual(len(data),20)
        rows=data['D2/video2']['rows']
        self.assertEqual(len(rows),228)
        self.assertEqual([r[0] for r in rows if r[2] is None],[4902])
        self.assertEqual(len(data['C6/video2']['rows']),51)
        self.assertEqual(len(data['C6/video0']['rows']),50)

    def test_unit_shift(self):
        data=payload(ROOT)
        self.assertEqual(data['C3/video2']['shifts'][0][:3],[7,-5,18])
        self.assertEqual(len(data['D1/video0']['shifts']),5)
        self.assertEqual(data['D1/video0']['rows'][0][0],4567)
