import unittest
from s2r_clearview import atlas as a


class PatrolEvidence(unittest.TestCase):
    def test_signed_without_return(self):
        self.assertFalse(a.finished(dict(signed=3, strict=0, reason='trace_end', steps=38, tasks=45)))

    def test_all_steps_and_strict_and_three(self):
        ok = dict(signed=3, strict=1, reason='complete', steps=27, tasks=27)
        self.assertTrue(a.finished(ok))
        for key, value in [('signed',2), ('strict',0), ('reason','drift_rotation'), ('steps',26)]:
            self.assertFalse(a.finished({**ok, key:value}))

    def test_geometry_ignores_label_and_height(self):
        one = dict(size=[8,8], boxes=[[1,1,2,3,1]], label='first')
        other = dict(size=[8,8], boxes=[[1,1,2,3,3]], label='second')
        moved = dict(size=[8,8], boxes=[[3,1,4,3,3]])
        self.assertEqual(a.footprint(one), a.footprint(other))
        self.assertNotEqual(a.footprint(one), a.footprint(moved))
        self.assertEqual(a.normalized(one), a.normalized(moved))

    def test_repeated_trajectory(self):
        with self.assertRaisesRegex(ValueError, 'trace'):
            a.distinct([dict(site='a', trace='T'), dict(site='b', trace='T')], ['site', 'trace'])

    def test_relative_path(self):
        for source in ('../bad', '/absolute'):
            with self.assertRaises(ValueError):
                a.local(source)

    def test_archive_hash_check(self):
        from unittest.mock import patch
        with patch.object(a, 'local', return_value=a.ROOT / 'Tools/p30w_motion/s2r_clearview/atlas.py'):
            with self.assertRaisesRegex(ValueError, 'trajectory SHA'):
                a.traces([dict(site='alpha', source='fake.npz', trace='0' * 64)])

    def test_aligned_actuator_headers(self):
        import io
        import numpy as np
        from zipfile import ZipFile
        for n in (16, 15):
            mem = io.BytesIO()
            np.savez(mem, plant=np.zeros((8,45)), command=np.zeros((8,3)), mit=np.zeros((8,n,6)))
            with ZipFile(mem) as z:
                if n == 16:
                    self.assertEqual(a.check_shapes(z), 8)
                else:
                    with self.assertRaisesRegex(ValueError, 'mit'):
                        a.check_shapes(z)

    def test_pinned_cohort_keeps_failures(self):
        from contextlib import closing
        import sqlite3
        with closing(sqlite3.connect(a.DB.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = list(map(dict, db.execute(a.SAME)))
        self.assertEqual(len(rows),92)
        self.assertEqual(len({r['trace'] for r in rows}),92)
        self.assertTrue(all(r['run']==1 for r in rows))
        self.assertEqual({r['site'] for r in rows if not a.finished(r)}, {'P04','P11','P111','P117'})
