from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from s2r_async.preflight import repeat
from s2r_async.ground import d


class Refused(unittest.TestCase):
    def test_no_provider_when_not_stopped(self):
        root=(Path.home() / 'Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/地面留出01')
        d.offline()
        with TemporaryDirectory() as temp:
            try:r=repeat((root,Path(temp),'DW','P81','xyz'))
            except KeyError as e:self.fail('no model in preflight denial '+str(e))
            self.assertEqual((r['initial'],r['attempts'],r['nonzero']),('not_stopped',0,0))
