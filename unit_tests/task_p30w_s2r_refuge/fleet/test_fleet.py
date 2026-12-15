import unittest
from s2r_refuge import fleet

class Fleet(unittest.TestCase):
    def test_catalog(self):
        maps,rows=fleet.design()
        self.assertEqual(len(maps),256)
        self.assertEqual(len({r['family'] for r in rows}),107)
        self.assertEqual(len({r['grid_cm'] for r in rows}),256)
        self.assertEqual(list(maps),[r['site'] for r in rows])

from tempfile import TemporaryDirectory
from pathlib import Path
from s2r_refuge import fleet_archive as archive,fleet_check
import json

class Snapshot(unittest.TestCase):
    def test_no_empty(self):
        with TemporaryDirectory() as d,self.assertRaises(ValueError):
            archive.inventory(Path(d))
    def test_no_link(self):
        with TemporaryDirectory() as d,self.assertRaises(ValueError):
            (Path(d)/'整批').symlink_to(Path(__file__).resolve().parent/'整批')
            archive.inventory(Path(d))

class Evidence(unittest.TestCase):
    def test_wrong_case(self):
        root=Path(__file__).resolve().parent/'整批'
        scene=json.loads((root/'设计.json').read_text())['maps']['R519']
        receipts=json.loads((root/'回执.json').read_text())
        row=next(r for r in receipts if r['id']=='R519' and r['case']=='link')
        result=fleet_check.check_one((root,scene,'nominal',row))
        self.assertFalse(result['verified'])
        self.assertIn('different batch receipt',result['error'])
    def test_physical(self):
        comparisons=fleet_check.read(Path(__file__).resolve().parent/'核验/对比.csv')
        self.assertEqual(len(comparisons),32)
        self.assertEqual([r['site'] for r in comparisons if r['optimistic']=='1'],['R519','R528'])
    def test_foreign_path(self):
        for name in ('../a','a/../b','/x','./x','x//b'):
            with self.assertRaises(ValueError):
                archive.relative(name)
