"""Every graded group must get a receipt, including the waypoint experiment."""
import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from s2r_reentry import grade

class Receipts(unittest.TestCase):
    def test_all_groups(self):
        with tempfile.TemporaryDirectory() as p:
            base=Path(p)
            for name,stage in grade.NAMES.items():
                f=base/name
                f.mkdir()
                spec=dict(cases={'batch':{}},jobs=[['batch']],table=[dict(label='x')])
                grade.write(f/'设计.json',spec)
                grade.write(f/'回执.json',[dict(episode=['batch'],captures=1)])
                with patch.object(grade,'design',return_value=spec),patch.object(grade,'ProcessPoolExecutor') as pool,patch('s2r_reentry.short.design',return_value=spec):
                    pool.return_value.__enter__.return_value.map.return_value=[dict(exposures=1)]
                    grade.check(f,base,1)
                file=base/(grade.TABLE[name]+'.json')
                self.assertTrue(file.is_file(),name)
                r=grade.load(file)
                self.assertEqual(r['group'],stage)
                self.assertEqual(r['report'],grade.sha(file.with_suffix('.csv')))
