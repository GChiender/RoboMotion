from pathlib import Path
import csv
import json
import shutil
import tempfile
import unittest
from s2r_stride import view

HERE=Path(__file__).resolve().parent
CSV=HERE.parent/'resume/正式'
DB=HERE.parents[1]/'task_p30w_s2r_response/main/巡检.sqlite3'


class Page(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html=view.render(CSV,DB)
        cls.data=json.loads(cls.html.split('id="data" type="application/json">')[1].split('</script>')[0])

    def test_example(self):
        self.assertIn('U801',self.data)
        case=self.data['U801']['runs']['pivot6000']
        self.assertEqual(case['pending'],'U801-pivot:P30W:1:0:15')
        self.assertEqual(case['stop'],780)
        self.assertEqual([s['connected'] for s in case['ticks']],[0,0,0,0,1,1])

    def test_local_only(self):
        self.assertTrue("connect-src 'none'" in self.html and '巡检恢复复盘' in self.html)
        self.assertNotIn(' src=',self.html)
        self.assertNotIn('https:',self.html)

    def test_all_cases(self):
        self.assertEqual(len(self.data),32)
        self.assertEqual(len({s['family'] for s in self.data.values()}),8)
        self.assertEqual(sum(s['dynamic'] for s in self.data.values()),4)
        with (CSV/'中断.csv').open(encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                s=self.data[row['site']]
                self.assertEqual(len(s['runs']),6)
                r=s['runs'][row['phase']+row['duration_ms']]
                self.assertEqual(r['trace'],row['trace'])
                self.assertEqual(r['trigger'],int(row['trigger_ms']))
                self.assertEqual(r['pending'],row['pending'])
                self.assertEqual([e['ms'] for e in r['ticks']],[200,400,1000,4000,6000,6200])
                self.assertEqual([e['stopped'] for e in r['ticks']],[0,0,1,1,1,1])

    def test_input_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for name in ('中断.csv','代次.csv'):
                shutil.copy(CSV/name,p)
                with (p/name).open('ab') as f:f.write(b'\n')
                with self.assertRaises(ValueError):view.render(p,DB)
                shutil.copy(CSV/name,p)
            self.assertEqual(view.render(p,DB),self.html)

    def test_raster(self):
        from unittest.mock import patch
        bad=[box[:] for box in view.BOXES['U801']]
        bad[0][0]+=1
        with patch.dict(view.BOXES,{'U801':bad}),self.assertRaisesRegex(ValueError,'map digest'):
            view.render(CSV,DB)

    def test_missing(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'missing.db'
            with self.assertRaises(sqlite3.Error):view.render(CSV,path)
            self.assertFalse(path.exists())
