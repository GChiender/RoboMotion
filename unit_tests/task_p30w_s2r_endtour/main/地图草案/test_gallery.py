import unittest, json, re
from pathlib import Path
from s2r_endtour.gallery import render

class TestGallery(unittest.TestCase):
    def test_embed(self):
        root=Path(__file__).resolve().parents[2]
        html=render(root)
        self.assertIn('id="payload"',html)
        data=json.loads(re.search(r'<script id="payload" type="application/json">(.*?)</script>',html).group(1))
        self.assertEqual(len(data),532)
        self.assertEqual(len({s['family'] for s in data}),123)
        self.assertTrue(all(len(s['runs'])==5 for s in data))
        v=next(s for s in data if s['site']=='V708')
        self.assertEqual(v['runs']['isolated']['outcome'],'stopped')
        self.assertEqual(v['runs']['reject']['legs'],[])
        self.assertEqual(v['runs']['normal']['order'],[1,3,2])
        self.assertIn('无动力学',html)
    def test_incomplete(self):
        with self.assertRaises((FileNotFoundError,ValueError)):
            render(Path(__file__).parent)
