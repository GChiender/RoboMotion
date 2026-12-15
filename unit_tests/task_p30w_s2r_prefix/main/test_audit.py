import unittest,sqlite3
from contextlib import closing
from pathlib import Path
import numpy as np
from s2r_prefix.run import HERE
from s2r_prefix import catalog,score
from s2r_coasting import brake_sim as b
class Audit(unittest.TestCase):
    def query(self,sql):
        with closing(sqlite3.connect((HERE/'巡检.sqlite3').as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
            return db.execute(sql).fetchall()
    def test_boolean_labels(self):
        rows=self.query("SELECT turn,joint,lo_ms,hi_ms,interval_4ms FROM prefix_verified_edges")
        self.assertEqual(len(rows),9)
        self.assertEqual(sum(r[-1] for r in rows),3)
        for name,axis,lo,hi,flag in rows:
            self.assertEqual(flag,int(-4<=lo<=hi<=4))
            self.assertFalse(flag and name.startswith('D'))
    def test_excluded_ticks(self):
        self.assertEqual(self.query("SELECT series,count(*) FROM prefix_clocks WHERE used=0 GROUP BY series"),[('CL2',792)])
        self.assertEqual(self.query("SELECT COUNT(*) FROM prefix_clocks WHERE (abs(offset_ms)<=1)!=used"),[(0,)])
    def test_schedule(self):
        self.assertEqual(self.query("SELECT count(*),min(begin_ms),max(end_ms) FROM prefix_windows WHERE window='opening' AND samples=10"),[(66,20,200)])
        self.assertEqual(self.query("SELECT event,count(*) FROM prefix_stops WHERE phase='settle' AND status='command' GROUP BY event ORDER BY event"),[('D1L',11),('D2L',11)])
    def test_continuous(self):
        self.assertEqual(self.query('SELECT count(*) FROM prefix_segments WHERE changed_target_ids=0 AND raw_disagreement=0 AND offset_ns=-637'),[(11,)])
        for err,final in self.query("SELECT error,final_yaw FROM prefix_components JOIN prefix_segments USING(branch) WHERE phase='all'"):
            self.assertLess(abs(err-final),.01)
    def test_no_simultaneous_or_future_samples(self):
        k,raw,a,_=next(b.read(b.DEV))
        ref=score.inputs(k,raw,a)
        for field,time in [('q','send_ns'),('dq','send_ns'),('raw_target','raw_target_send_ns'),('raw_imu','raw_imu_send_ns')]:
            j=raw[time].searchsorted(a['t'][0])
            raw[field][j:]=np.nan
        fresh=score.inputs(k,raw,a)
        for field in ref:np.testing.assert_array_equal(fresh[field],ref[field])
