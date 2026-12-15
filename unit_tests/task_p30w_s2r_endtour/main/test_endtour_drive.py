from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from s2r_endtour import drive
class Register(TestCase):
    def test_bind(self):
        with TemporaryDirectory() as d:
            result=[]
            def init(*args):
                result.append(drive.previous.run.registration())
            with patch.object(drive.anchor,'simulate',init):
                drive.run_case(Path(d)/'normal/V708','V708','legacy')
            meta=result[0]['endtour']
            self.assertFalse(meta['device'])
            self.assertEqual(meta['source'],drive.previous.CLOCK)
            self.assertTrue(meta['offline'])
            self.assertEqual(meta['horizon_ms'],900000)
    def test_wrong_scene(self):
        self.assertFalse(drive.admissible('legacy','V701'))
        self.assertFalse(drive.admissible('full','../V702'))
        self.assertFalse(drive.admissible('cut','V705'))
