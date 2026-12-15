"""Reject controlled corruptions in copies. The physical archive stays read-only."""
import copy,sys,tempfile,unittest,sqlite3
from pathlib import Path
from contextlib import closing
from audit import load,read,check_events,check_arrays,check_db

ROOT=Path(sys.argv.pop(1))
FOLDER=ROOT/'P01'

class AuditCorruption(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=read(FOLDER/'map.json')
        cls.z=load(FOLDER/'P01-cross.json.gz')
        cls.raw=read(next(Path(name) for name in read(ROOT/'inputs.json')['sources'] if name.endswith('/model_v2.json')))
        cls.a=check_arrays(cls.z,cls.m,cls.raw)
    def test_forbidden(self):
        a=self.a.copy()
        i=next(i for i,e in enumerate(self.z['events']) if e['truth_person'])
        a[10*i+1,7]=.01
        with self.assertRaisesRegex(ValueError,'motion without permit'):
            check_events(self.z,self.m,a,FOLDER)
    def test_clearance_drop(self):
        data=copy.deepcopy(self.z)
        i=next(i for i,e in enumerate(data['events']) if 'RESUME' in e['effects'])
        data['events'][i-1]['observations']['clearance_confirmed']=False
        with self.assertRaisesRegex(ValueError,'premature release'):
            check_events(data,self.m,self.a,FOLDER)
    def test_receipt_replay(self):
        data=copy.deepcopy(self.z)
        done=[e for e in data['events'] if e['done']]
        done[1]['action_id']=done[0]['action_id']
        with self.assertRaisesRegex(ValueError,'replayed or invalid arrival'):
            check_events(data,self.m,self.a,FOLDER)
    def test_wrong_dynamics(self):
        data=copy.deepcopy(self.z)
        data['trace'][11][1]+=.004
        with self.assertRaisesRegex(ValueError,'translation integral'):
            check_arrays(data,self.m,self.raw)
    def test_missing_db_event(self):
        with tempfile.TemporaryDirectory() as folder:
            db=Path(folder)/'corrupt.db'
            db.write_bytes((FOLDER/'P01-nominal.db').read_bytes())
            with closing(sqlite3.connect(db)) as conn:
                conn.execute("UPDATE events SET answer=json_set(answer, '$.status', 'HOLD') WHERE event='t200'")
                conn.commit()
            with self.assertRaisesRegex(ValueError,'sqlite event'):
                check_db(db,load(FOLDER/'P01-nominal.json.gz'))
    def test_early_release(self):
        data=copy.deepcopy(self.z)
        e=next(e for e in data['events'] if e['truth_person'] and not e['observations']['visible'])
        e['permit']=True
        with self.assertRaisesRegex(ValueError,'premature release'):
            check_events(data,self.m,self.a,FOLDER)

if __name__=='__main__':unittest.main(verbosity=2)
