from pathlib import Path
import tempfile
import unittest
from s2r_legspeed.sight_report import totals, build, run

class DispatchExport(unittest.TestCase):
    def test_common_error(self):
        r=dict(site='P41',case='common_low',outcome='no_anchor',reason='occupied',
               first='clear',old_first='clear',c_hit=0,hazard='1',stop_ms='340',same_trace=0)
        a=totals([r],[])[0]
        self.assertEqual(a['first_release'],1)
        self.assertEqual(a['occupied'],1)
        self.assertEqual(a['initial_occupied'],0)
        self.assertEqual(a['same_trace'],0)

    def test_single_order(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            d=Path(tmp)
            r=dict(site='P41',case='clear',outcome='complete',reason='clear',
                   first='clear',old_first='clear',c_hit=0,hazard='0',stop_ms='-1',same_trace=1,frames='50')
            build(d,[r],[],[],[])
            self.assertTrue((d/'正式/报告.md').exists())
            self.assertFalse((d/'正式/制动.csv').exists())
            with self.assertRaises(ValueError):run(d,15)
