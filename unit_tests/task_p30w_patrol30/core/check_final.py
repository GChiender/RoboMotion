from pathlib import Path
import gzip,sqlite3,hashlib,json,re,csv,unittest
import numpy as np
import mujoco as mj
ROOT=(Path.home() / 'Workspace/RoboDog/实验/P30W_Agent巡检/巡检30_20261212_01')
J=Path(__file__).parent
def read(f):return json.loads(f.read_text())
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
class Delivered(unittest.TestCase):
    def test_catalog(self):
        with sqlite3.connect((ROOT/'巡检索引.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0],'ok')
            self.assertEqual(db.execute('select count(*) from runs').fetchone()[0],366)
            self.assertEqual(db.execute('select count(*) from review').fetchone()[0],sum(1 for c, in db.execute('select classification from inspections') if c!='normal'))
            self.assertEqual(db.execute("select count(*),sum(receipts),sum(returned) from runs where model in ('v5','v5-new')").fetchone(),(36,852,36))
            for path, in db.execute('select trace from runs union all select path from inspections'):
                self.assertTrue((ROOT/path).is_file())
    def test_mjcf(self):
        with sqlite3.connect((ROOT/'巡检索引.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
            rows=list(db.execute('select geometry,xml from environments'))
        self.assertEqual(len(rows),36)
        for geom,xml in rows:
            model=mj.MjModel.from_xml_path(str(ROOT/xml))
            self.assertEqual(model.nu,16)
            self.assertEqual(model.body_geomnum[0],5+len(read(ROOT/geom)['boxes']))
    def test_repeat(self):
        a=ROOT/'全身调度_v5';b=J/'spotcheck'
        for n in ['P19.json','P19-1.png','P19-2.png','P19-3.png']:
            self.assertEqual(digest(a/n),digest(b/n))
        self.assertEqual(gzip.decompress((a/'P19.json.gz').read_bytes()),gzip.decompress((b/'P19.json.gz').read_bytes()))
        with np.load(a/'P19.npz') as x,np.load(b/'P19.npz') as y:
            for k in x.files:np.testing.assert_array_equal(x[k],y[k])
    def test_holdout(self):
        base=ROOT/'全身调度_v5';other=ROOT/'新图复验/v5'
        self.assertEqual(read(base/'controller.json'),read(other/'controller.json'))
        self.assertEqual(read(base/'controller.json')['sha256'],digest(Path('Tools/p30w_motion/patrol30/coupled.py')))
        for d in [base,other]:
            for r in read(d/'results.json'):
                self.assertIsNone(r['trip_ms'])
                self.assertTrue(r['passed'])
                with np.load(d/(r['id']+'.npz')) as z:
                    self.assertTrue(np.all(z['warm_rates'][-25:]<=[.01,.05]))
                    for key in ('requested','command'):
                        self.assertLessEqual(np.linalg.norm(z[key][:,:2],axis=1).max(),.20000001)
    def test_docs(self):
        for name in ['巡检验收.md','项目总目标.md']:
            for link in re.findall(r'\]\(([^)]+)\)',(ROOT/name).read_text()):
                self.assertTrue((ROOT/link).exists(),link)
        s=(ROOT/'巡检交互回放.html').read_text()
        self.assertNotIn('/*DATA*/',s)
        self.assertEqual(s.count('data:image/png'),1)
        self.assertNotIn('<script src',s)
    def test_frozen(self):
        for line in (J/'frozen.sha256').read_text().splitlines():
            sha,path=line.split()
            self.assertEqual(digest(Path(path)),sha)
if __name__=='__main__':unittest.main(verbosity=2)
