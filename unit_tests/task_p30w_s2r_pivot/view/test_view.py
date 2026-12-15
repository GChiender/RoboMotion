from pathlib import Path
import csv, hashlib, json, shutil, tempfile, unittest
from s2r_pivot import view

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'main/分轴'
REF=ROOT.parents[1]/'task_p30w_s2r_prefix/main/分解/航向.csv'

class View(unittest.TestCase):
    def test_inline(self):
        text=view.render(SRC)
        self.assertIn('余转对照',text)
        self.assertIn("connect-src 'none'",text)
        self.assertNotIn(' src=',text)
        self.assertNotIn('http:',text)
        self.assertNotIn('https:',text)
        p=json.loads(text.split('<script id="data" type="application/json">')[1].split('</script>')[0])
        self.assertEqual(len(p['matrix']),16)
        self.assertEqual(len(p['imu']),4)
        self.assertAlmostEqual(p['matrix']['D1L/0']['total']['v'][31],2.373306733822287)

    def test_reference(self):
        self.assertEqual(hashlib.sha256(REF.read_bytes()).hexdigest(),view.PIN)
        with REF.open(encoding='utf-8-sig') as f:
            self.assertEqual(view.IMU,{r['event']:float(r['meas']) for r in csv.DictReader(f)
                if r['branch']=='sr9' and r['phase']=='stop' and float(r['duration_ms'])==400})

    def mutate(self,name,what):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            d=Path(tmp)
            for file in SRC.glob('*.csv'):shutil.copy(file,d)
            f=d/(name+'.csv')
            lines=f.read_text().splitlines()
            what(lines)
            f.write_text('\n'.join(lines))
            with self.assertRaises(ValueError):view.render(d)

    def test_missing(self):self.mutate('组合',lambda l:l.pop())
    def test_dup(self):self.mutate('贡献',lambda l:l.append(l[1]))
    def test_mix(self):self.mutate('贡献',lambda l:l.__setitem__(1,','.join(l[1].split(',')[:-1]+['0.9'])))
    def test_nan(self):self.mutate('组合',lambda l:l.__setitem__(1,','.join(l[1].split(',')[:-1]+['nan'])))
    def test_sum(self):self.mutate('组合',lambda l:l.__setitem__(1,','.join(l[1].split(',')[:-1]+['0'])))
    def test_stable(self):self.assertEqual(view.render(SRC),view.render(SRC))

    def test_restore_python_only(self):
        """Rebuild without repository templates, browser, IMU or project modules."""
        import subprocess, sys
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            d=Path(temp)
            shutil.copy(view.__file__,d/'view.py')
            for name in ('组合.csv','贡献.csv'):
                shutil.copy(SRC/name,d)
            subprocess.run([sys.executable,'-I','-B','view.py','.','out.html'],cwd=d,check=True)
            self.assertEqual((d/'out.html').read_bytes(),(ROOT/'正式/余转对照.html').read_bytes())

    def test_matrix_source(self):
        text=view.render(SRC)
        p=json.loads(text.split('<script id="data" type="application/json">')[1].split('</script>')[0])
        for idx,name in enumerate(('组合.csv','贡献.csv')):
            self.assertEqual(hashlib.sha256((SRC/name).read_bytes()).hexdigest(),p['hashes'][idx])
            with (SRC/name).open(encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    data=p['matrix'][r['event']+'/'+r['lead']]
                    if not idx:
                        for s in view.STAGES:self.assertEqual(data[s]['v'][int(r['mask'])],float(r[s]))
                    else:
                        self.assertEqual(data[r['stage']]['effects'][view.GROUPS.index(r['axes'])],
                                         [float(r[k]) for k in ('contribution','lowest','highest')])
