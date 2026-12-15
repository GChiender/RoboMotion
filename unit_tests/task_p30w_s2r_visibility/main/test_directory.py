import unittest
from s2r_visibility import directory as d

class Directory(unittest.TestCase):
    def test_all_layouts(self):
        rows=d.read()
        self.assertEqual((200,93,200),(len(rows),len({r['family'] for r in rows}),len({r['grid_cm'] for r in rows})))
        for r in rows:
            args=d.launch(r['site'])
            self.assertIn(r['site'],args)
            if r['site'].startswith('M'):
                self.assertEqual(args[-1],'base')
                self.assertIn(r['mask_clean'],(0,1))
            else:
                self.assertEqual(args[-1],'接近校时')
                self.assertIsNone(r['mask_clean'])

    def test_do_not_relabel(self):
        rows={r['site']:r for r in d.read()}
        self.assertEqual(sum(r['mask_clean']==1 for r in rows.values()),19)
        self.assertEqual(rows['M323']['mask_overlap_ms'],60)
        self.assertEqual(rows['M325']['mask_complete'],0)
        self.assertEqual(rows['M329']['base_complete'],0)

    def test_no_free_parameter(self):
        for key in ('','M333','M301 mask','P46;','K201/../','--help','F01\n', 'M３０１'):
            with self.assertRaises(ValueError):
                d.launch(key)
