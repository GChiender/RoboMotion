import csv,json,shutil,tempfile,unittest
from pathlib import Path
from s2r_response import chart
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'cycle/正式'

class Chart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text=chart.render(SRC)
        cls.data=json.loads(cls.text.split('id="data" type="application/json">')[1].split('</script>')[0]) if 'id="data" type="application/json">' in cls.text else {}
    def test_inline(self):
        self.assertIn('步频与相位',self.text)
        self.assertIn("connect-src 'none'",self.text)
        self.assertNotIn('http:',self.text)
        self.assertNotIn('https:',self.text)
        self.assertNotIn(' src=',self.text)
    def test_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for n in ('分解','汇总','频率'):shutil.copy(SRC/(n+'.csv'),p)
            self.assertEqual(chart.render(p),self.text)
            with (p/'频率.csv').open('ab') as f:f.write(b'0')
            with self.assertRaises(ValueError):chart.render(p)
    def test_missing(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises((OSError,ValueError)):chart.render(Path(d))
    def test_default(self):
        self.assertIn('wheel',self.data)
        b=self.data['wheel']['all']
        self.assertAlmostEqual(b[0]['rmse'],2.29318298,places=7)
        self.assertAlmostEqual(b[15]['rmse'],2.44945292,places=7)
        share=100*(b[15]['parts'][0]-b[0]['parts'][0])/(b[15]['mse']-b[0]['mse'])
        self.assertEqual(round(share,1),98.4)
    def test_channels(self):
        self.assertEqual(set(self.data),{'leg','wheel','gyro'})
        for k,block in self.data.items():
            self.assertEqual(set(block),{'all','D1L','D1R','D2L','D2R'})
            for name,rows in block.items():
                self.assertEqual(len(rows),27)
                for r in rows:
                    self.assertAlmostEqual(sum(r['parts']),r['mse'])
                    self.assertAlmostEqual(r['rmse']**2,r['mse'])
                    self.assertTrue(all(v>=0 for v in r['parts']))
                    self.assertEqual(len(r['axes']),{'leg':12,'wheel':4,'gyro':3}[k])
                    self.assertAlmostEqual(sum(v*v for v in r['axes'])/len(r['axes']),r['mse'])
                    if name!='all':
                        self.assertEqual(r['usable'],k!='gyro')
                        self.assertGreater(r['hz'],0)
                        self.assertGreater(r['real'],0)
                    else:self.assertEqual(r['n'],2610)
    def test_source(self):
        self.assertTrue(self.data)
        with (SRC/'频率.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['series']!='D12':continue
                item=self.data[r['kind']][r['event']][int(r['trial'])]
                self.assertEqual(item['real'],float(r['real_hz']))
                self.assertEqual(item['hz'],float(r['sim_hz']))
                self.assertAlmostEqual(item['parts'][0],float(r['phase']))
if __name__=='__main__':unittest.main()
