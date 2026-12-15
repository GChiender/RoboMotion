import unittest

from s2r_rgb.unseen import unseen, preflight


class NewLayouts(unittest.TestCase):
    def test_layouts(self):
        layouts = unseen()
        self.assertEqual([f'P{i}' for i in range(37,43)], [s['id'] for s in layouts])
        rows = preflight(layouts)
        self.assertEqual(6, len({r['footprint'] for r in rows}))
        for row in rows:
            self.assertGreater(row['longest_m'], 1.1)
            self.assertTrue(row['detours'] or row['max_turn_deg'] >= 90)
            self.assertLessEqual(row['tasks'], 48)

    def test_duplicate(self):
        import copy
        layouts = unseen()
        layouts[1] = dict(copy.deepcopy(layouts[0]), id='P38')
        with self.assertRaisesRegex(ValueError, 'duplicate geometry'):
            preflight(layouts)

    def test_odd_point(self):
        layouts = unseen()
        layouts[0]['points'][0][1] = 1.5
        with self.assertRaisesRegex(ValueError, 'point grid'):
            preflight(layouts)

    def test_mutation_isolation(self):
        seen = unseen()
        seen[0]['start'][0] = 0.1
        self.assertEqual(unseen()[0]['start'][0], 1.4)
