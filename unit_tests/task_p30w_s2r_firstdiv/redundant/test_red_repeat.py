import tempfile
import unittest
from pathlib import Path
from s2r_firstdiv.red_repeat import same_files

class Reproduction(unittest.TestCase):
    def test_digests(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            a,b=Path(d)/'a',Path(d)/'b'
            a.mkdir();b.mkdir()
            (a/'test.csv').write_text('a')
            with self.assertRaises(ValueError):same_files(a,b)
            (b/'test.csv').write_text('b')
            with self.assertRaises(ValueError):same_files(a,b)
            (b/'test.csv').write_text('a')
            self.assertEqual(same_files(a,b),1)
