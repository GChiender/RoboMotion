import tempfile
import unittest
from pathlib import Path
from s2r_firstdiv.red_report import build, ordered, run

class Export(unittest.TestCase):
    def test_order(self):
        a=dict(site='P144',case='low')
        b=dict(site='P41',case='clear')
        for bad in [[b,a],[a,a],[a],[a,b,b]]:
            with self.assertRaises(ValueError):ordered([a,b],bad)
        self.assertTrue(ordered([a,b],[a,b]))

    def test_subset(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            root=Path(d)
            normal=dict(site='P41',case='clear',stop_ms='-1',reason='clear',
                        hazard='0',legacy_stop_ms='-1',legacy_reason='clear',
                        frames='314',outcome='complete',a_hit=0,b_hit=0,high_hit=0)
            build(root,[normal],[],[])
            self.assertTrue((root/'正式/报告.md').is_file())
            self.assertFalse((root/'正式/制动.csv').exists())
            self.assertFalse((root/'正式/压力.csv').exists())
            self.assertTrue((root/'复核.sqlite3').exists())
            with self.assertRaises(ValueError):run(root,32)
