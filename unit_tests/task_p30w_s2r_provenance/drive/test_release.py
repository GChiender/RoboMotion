import tempfile
import unittest
from pathlib import Path
import numpy as np
from s2r_provenance import drive_run as d


class TestArchive(unittest.TestCase):
    def test_portable(self):
        with tempfile.TemporaryDirectory() as tmp:
            filename = Path(tmp)/'q.npz'
            values = np.arange(120, dtype=float).reshape(2,5,12)
            self.assertTrue(hasattr(d, 'save_speed'))
            d.save_speed(filename, values)
            np.testing.assert_array_equal(d.load_speed(filename), values)
            with np.load(filename, allow_pickle=False) as z:
                self.assertEqual(z.files,['speed'])
            with self.assertRaises(FileExistsError):
                d.save_speed(filename, values)
            with self.assertRaises(ValueError):
                d.save_speed(Path(tmp)/'bad.npz', values.astype(object))
