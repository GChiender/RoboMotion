"""Assertions for the completed four-channel evidence set."""
from pathlib import Path
import json
import sqlite3
import unittest
from s2r_legspeed.sight_patrol import read,sha,inputs

ROOT=Path(__file__).parent
FORMAL=ROOT/'正式'

class Evidence(unittest.TestCase):
    def test_orders(self):
        rows=read(FORMAL/'工单.csv')
        guards=inputs()
        self.assertEqual(len(rows),272)
        for r,(e,_) in zip(rows,guards,strict=True):
            self.assertEqual((r['site'],r['case']),(e['site'],e['case']))
            self.assertEqual(r['all_rays'],'1')
            c=r['case']
            if c=='clear':
                self.assertEqual((r['outcome'],r['stop_ms']),('complete','-1'))
                continue
            self.assertEqual(int(r['stop_ms'])-int(r['decision_capture_ms']),40)
            if c=='common_low':
                self.assertEqual((r['first'],r['next_observation'],r['extra_ms']),('clear','occupied','100'))
            elif c=='silent_low':
                self.assertEqual((r['first'],r['old_first'],r['same_trace']),('occupied','clear','1'))
            elif c in ('missing_clear','missing_low','blind_low','stale'):
                self.assertIn(r['first'],('missing','stale','uncertain'))

    def test_latched(self):
        rows=read(FORMAL/'制动.csv')
        self.assertEqual(len(rows),238)
        for r in rows:
            self.assertEqual((r['contact'],r['end_stable'],r['resume_ms']),('0','1','-1'))
            self.assertGreater(float(r['min_m']),0)

    def test_visibility_and_index(self):
        report=json.loads((FORMAL/'汇总.json').read_text())
        self.assertEqual(report['scans'],283134)
        self.assertEqual(report['risk']['overlap'],34)
        path=ROOT/'复核.sqlite3'
        self.assertEqual(sha(path),report['sqlite_sha256'])
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        try:
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone(),('ok',))
            self.assertEqual(db.execute('SELECT COUNT(*), SUM(frames) FROM 工单').fetchone(),(272,283134))
            self.assertEqual(db.execute("SELECT site,decision,usable FROM 视场 WHERE legacy='clear'").fetchall(),
                             [('P116','uncertain',1)])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM 视场 WHERE decision='clear'").fetchone(),(0,))
        finally:db.close()
