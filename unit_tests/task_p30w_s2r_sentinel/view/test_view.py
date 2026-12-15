import csv
from pathlib import Path
import tempfile
import unittest
from s2r_sentinel import view


class Display(unittest.TestCase):
    def test_unknown_number(self):
        self.assertIsNone(view.number(""))
        self.assertEqual(view.number("12.5"),12.5)
        for v in ("nan","-inf","N/A"):
            with self.assertRaises(ValueError):
                view.number(v)

    def test_intervals(self):
        seq = []
        for i in (0,20,100,120,160):
            view.merge(seq,i)
        self.assertEqual(seq, [[0,40],[100,140],[160,180]])

    def test_escape(self):
        page = view.html([dict(name="</script><script>throw 1")])
        self.assertNotIn("<script>throw",page)
        self.assertNotIn("http:",page)
        self.assertNotIn("https:",page)
        self.assertIn("connect-src 'none'",page)

    def test_unexpected_site(self):
        with self.assertRaises(ValueError):
            view.key(dict(site="N417",layout="new",kind="blind"))

    def test_key(self):
        self.assertNotEqual(view.key(dict(site="N411",layout="new",kind="avoid_plus")),
                            view.key(dict(site="N411",layout="base",kind="avoid_plus")))

    def test_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"核验"
            p.mkdir()
            with (p/"任务.csv").open("w") as f:
                csv.writer(f).writerow(["site","kind","layout"])
            with self.assertRaises(ValueError):
                view.render(p.parent)
