import unittest
from s2r_coast import fleet

class Fleet(unittest.TestCase):
    def test_catalog(self):
        maps,rows=fleet.design()
        self.assertEqual(len(maps),320)
        self.assertEqual(len({r['family'] for r in rows}),107)
        self.assertEqual(len({r['grid_cm'] for r in rows}),320)
        self.assertEqual(list(maps),[r['site'] for r in rows])
        self.assertEqual(tuple(fleet.ledger.CASES),('nominal','link'))
from tempfile import TemporaryDirectory
from pathlib import Path
from s2r_coast import fleet_archive as archive,fleet_check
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
        self.assertEqual(len(comparisons),64)
        self.assertTrue(all(r['same_route']=='0' and float(r['flat_m']) < float(r['reserved_m']) for r in comparisons))
    def test_foreign_path(self):
        for name in ('../a','a/../b','/x','./x','x//b'):
            with self.assertRaises(ValueError):
                archive.relative(name)

class ArchiveCatalog(unittest.TestCase):
    def test_signature_mismatch(self):
        root=Path(__file__).resolve().parent
        with TemporaryDirectory(dir=root) as temp:
            dest=Path(temp)/'restore'
            with self.assertRaisesRegex(ValueError,'digest'):
                archive.recover(root/'平面备份.sqlite3',dest,'0'*64)
            self.assertFalse(dest.exists())

    def test_same_summary_wrong_site(self):
        from contextlib import closing
        import sqlite3
        root=Path(__file__).resolve().parent
        with closing(sqlite3.connect(':memory:', uri=True)) as db:
            db.execute('attach database ? as snapshot',((root/'平面备份.sqlite3').as_uri()+'?mode=ro&immutable=1',))
            db.execute('create table missions as select * from snapshot.missions')
            db.execute('create table files as select path,sha256 from snapshot.files')
            db.execute('detach database snapshot')
            entries=fleet_check.read(root/'核验/明细.csv')
            archive.match_index(db,entries)
            # Preserve every aggregate while breaking the site-to-trace association.
            db.execute("update missions set site='X999' where site='T732' and scenario='link'")
            with self.assertRaisesRegex(ValueError,'catalog mismatch'):
                archive.match_index(db,entries)
