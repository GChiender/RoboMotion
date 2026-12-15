import tempfile,unittest
from pathlib import Path
import numpy as np
from s2r_provenance import audit,fixture
from test_monitor import C,Q

class Replay(unittest.TestCase):
    def setUp(self):
        cap=fixture.Capture(C,'clean',444)
        for t in range(-3180,101,20):cap.tick(t,Q[:2],Q,False)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'capture.npz'
            cap.save(path)
            with np.load(path,allow_pickle=False) as z:self.z=dict(z)
        self.info=dict(site='K',method='clean',observations=cap.gate.seen,alarm=None,reason=None,seed=444)
        self.maps={'K':{'size':[12,12]}}
        self.q=np.stack([Q]*len(self.z['local']))
    def test_proof(self):
        audit.check_visual(self.z,self.info)
        self.assertEqual(audit.projections(self.z,self.q,self.info,None,self.maps),self.info['observations'])
    def test_corrupt_pixel(self):
        self.z['corners'][0,0,0,0]+=.0625
        with self.assertRaisesRegex(Exception,'corner projection'):
            audit.projections(self.z,self.q,self.info,None,self.maps)
    def test_missing_read(self):
        self.z['reference'][-1,0]+=100
        with self.assertRaisesRegex(Exception,'decision mismatch'):
            audit.check_visual(self.z,self.info)
    def test_coverup(self):
        self.z['checks'][-1,2]=1
        with self.assertRaisesRegex(Exception,'decision mismatch'):
            audit.check_visual(self.z,self.info)
