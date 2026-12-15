import json, unittest
from pathlib import Path
from s2r_prefix import panel
SOURCE=Path(__file__).resolve().parents[1]/'main/复算'

class Panel(unittest.TestCase):
    def test_render(self):
        s=panel.render(SOURCE)
        self.assertIn('初态对照',s[:500])
        self.assertIn('D2L',s)
        self.assertNotIn('https:',s)
        self.assertNotIn('http:',s)

    def test_controls(self):
        page=panel.render(SOURCE)
        for key in ['series','branch','windows','axes','detail','phase','stops','source']:
            self.assertIn('id="'+key+'"',page[:18000])

    def test_evidence(self):
        data=panel.collect(SOURCE)
        row=data['D1']['rolling']
        self.assertAlmostEqual(row['win']['opening']['leg'],.011610955231504079)
        self.assertAlmostEqual(data['CL2']['sr9']['win']['opening']['axes']['FL_hip_joint']['rmse'],.014894406842468101)
        self.assertEqual(row['route']['tick_ns'],'1797070548480003265')
        self.assertEqual(row['events']['D1L']['settle']['status'],'command')
        self.assertIsNone(row['events']['D1L']['settle']['sim_deg'])
        self.assertEqual(row['events']['D1R']['tail']['status'],'outside')

    def test_count(self):
        data=panel.collect(SOURCE)
        rows=[s for g in data.values() for s in g.values()]
        self.assertEqual(sum(len(w['axes']) for s in rows for w in s['win'].values()),6270)
        self.assertEqual(sum(len(e) for s in rows for e in s['events'].values()),616)
        self.assertEqual(sum(e['settle']['status']=='command' for s in rows for e in s['events'].values()),22)

    def test_reject_untrusted(self):
        from unittest.mock import patch
        with patch.object(Path,'read_bytes',return_value=b'dummy'):
            with self.assertRaises(ValueError):panel.collect(SOURCE)

    def test_branches(self):
        s=panel.render(SOURCE)
        self.assertIn('id="comparison"',s[:20000])
        self.assertIn('11 个方案',s[:20000])
