"""Assertions on the complete offline evidence package."""
import json
from pathlib import Path
import sqlite3
import unittest
from s2r_firstdiv.red_patrol import inputs,read,sha
from s2r_firstdiv.red_audit import EXPECTED

HOME=Path(__file__).resolve().parent
ORDERS=HOME/'正式'

class Archive(unittest.TestCase):
    def test_grid(self):
        actual=read(ORDERS/'工单.csv')
        jobs=inputs()
        self.assertEqual(len(jobs),272)
        self.assertEqual(len(actual),len(jobs))
        for r,(event,_) in zip(actual,jobs,strict=True):
            self.assertEqual((r['site'],r['case']),(event['site'],event['case']))
            self.assertEqual(r['reason'],EXPECTED[r['case']])
            if r['case']=='single_clear':
                self.assertEqual((r['legacy_reason'],r['outcome']),('uncertain','complete'))
            elif r['case']=='single_low':
                self.assertEqual((r['a_missing'],r['b_missing'],r['b_hit']),('121','0','1'))
            elif r['case']=='split_low':
                self.assertEqual((r['a_hit'],r['b_hit'],r['ab_hit']),('0','0','1'))
            elif r['case']=='stale':
                self.assertEqual(int(r['b_ms'])-int(r['a_ms']),100)
            if r['reason']!='clear':
                self.assertEqual(int(r['stop_ms'])-int(r['capture_ms']),40)

    def test_brakes(self):
        brakes=read(ORDERS/'制动.csv')
        self.assertEqual(len(brakes),204)
        for r in brakes:
            self.assertEqual((r['contact'],r['safe'],r['end_stable'],r['resume_ms']),('0','1','1','-1'))
            self.assertGreater(float(r['min_m']),0)
            self.assertEqual(r['base_contact'],'0' if r['case']=='common_clear' else '1')
            self.assertIn(int(r['world_ms']),range(40,121,20))

    def test_index(self):
        path=HOME/'复核.sqlite3'
        meta=json.loads((ORDERS/'汇总.json').read_text())
        self.assertEqual(meta['sqlite_sha256'],sha(path))
        db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
        try:
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone(),('ok',))
            self.assertEqual(db.execute('SELECT COUNT(*), SUM(frames) FROM 工单').fetchone(),(272,328212))
            self.assertEqual(db.execute('SELECT SUM(release) FROM 压力 WHERE condition=?',('silent_common',)).fetchone(),(34,))
        finally:db.close()
