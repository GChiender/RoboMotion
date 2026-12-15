import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from s2r_floorframe import patrol
class Normal(unittest.TestCase):
    def test_clear_alone(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(patrol,'stamp',return_value={}):
            dst=Path(tmp)/'orders'
            original=patrol.ProcessPoolExecutor
            from concurrent.futures import ThreadPoolExecutor
            with patch.object(patrol,'ProcessPoolExecutor',ThreadPoolExecutor),patch.object(patrol,'one',return_value=(
                dict(site='P1',case='clear',reason='clear',stop_ms=-1),None,[dict(frame=1)])):
                patrol.run(dst,1,[({},[])])
            self.assertTrue((dst/'工单.csv').is_file())
            self.assertFalse((dst/'制动.csv').exists())
