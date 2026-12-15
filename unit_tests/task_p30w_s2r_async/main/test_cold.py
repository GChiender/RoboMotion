from pathlib import Path
from tempfile import TemporaryDirectory
import json,unittest,os
import numpy as np
from s2r_async.cold import one,route


class Cold(unittest.TestCase):
    def test_preflight_refusal(self):
        route.mission.offline()
        base=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉')
        with TemporaryDirectory() as d:
            try:
                rec=one((Path(d),base/'本台图像时序01',base/'全图制动01/地图.json','P01','sr9','native','normal'))
            except KeyError as exc:
                self.fail('refusal before a provider call must be logged, missing '+str(exc))
            self.assertEqual(rec['outcome'],'REVIEW')
            self.assertEqual(rec['attempts'],[])
            self.assertEqual(rec['acks'],0)
            with np.load(Path(d)/rec['folder']/rec['name']/'trace.npz') as z:
                self.assertFalse(z['requested'].any())
