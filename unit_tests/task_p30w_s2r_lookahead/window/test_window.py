from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from s2r_lookahead import window as win
ROOT=Path(__file__).resolve().parents[1]

class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=win.collect(ROOT)

    def test_windows(self):
        rows=self.data['windows']
        self.assertEqual(len(rows),10)
        self.assertEqual(sum(len(w['data']) for w in rows),4753)
        self.assertEqual([w['span'] for w in rows if w['span']],[51596.027,1303.998])
        self.assertEqual([w['pairs'] for w in rows[-4:]],[6,32,16,271])

    def test_condition(self):
        self.assertEqual(len(self.data['pairs']),48)
        self.assertEqual(self.data['stats']['blur9']['held'],[681,1276])
        self.assertEqual(len(self.data['stats']['cover50']['miss']),9)
        self.assertEqual(self.data['stats']['cover50']['held'],[])
        self.assertEqual(self.data['stats']['black']['false'],14)

    def test_modified(self):
        with TemporaryDirectory() as d:
            src=Path(d)/'optic/正式'
            src.mkdir(parents=True)
            for name in win.LOCK:
                (src/name).write_text('bad')
            with self.assertRaises(ValueError):win.collect(Path(d))

    def test_privacy(self):
        page=win.render(ROOT)
        for bad in ['http:','https:','file:','fetch(','/home/','<img','data:image','video0_digest','sha256']:
            self.assertNotIn(bad,page)
        self.assertIn("connect-src 'none'",page)
        self.assertLess(len(page.encode()),440000)
