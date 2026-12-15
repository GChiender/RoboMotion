from unittest import TestCase
from s2r_mapshift.source import panel,excluded
class Sites(TestCase):
    def test_different(self):
        rows=panel()
        self.assertEqual(len(rows),30)
        for key in ('family','grid_cm','shape','site'):
            self.assertEqual(len(set(x[key] for x in rows)),30)
    def test_excluded(self):
        self.assertEqual(len(excluded()),60)
        self.assertTrue(set(x['family'] for x in panel()).isdisjoint(excluded()))
