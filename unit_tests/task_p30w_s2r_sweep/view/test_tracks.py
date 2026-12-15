import unittest
import numpy as np
from s2r_sweep import tracks


class TestTracks(unittest.TestCase):
    def test_return_start(self):
        k = np.array([0,0,1,1,2,2,3,3])
        self.assertEqual(tracks.return_start(k,[0,40,80]),120)
        self.assertIsNone(tracks.return_start(k,[0,40]))
        self.assertIsNone(tracks.return_start(k[:6],[0,40,80]))

    def test_bad_clock(self):
        with self.assertRaises(ValueError):
            tracks.return_start(np.arange(20),[0,20,61])

    def test_no_mix(self):
        with self.assertRaises(ValueError):
            tracks.validate_keys([dict(site='S601',kind='avoid_clear',plan='buffer')]*224,'buffer')

    def test_sampling(self):
        idx = tracks.sample_indices(18001,[191400,318320])
        self.assertEqual(idx[0],0)
        self.assertIn(18000,idx)
        self.assertTrue(set(range(701)).issubset(idx))
        self.assertIn(191400//20,idx)
        self.assertLessEqual(np.diff(idx).max(),10)
        with self.assertRaises(ValueError):
            tracks.sample_indices(10,[200])

    def test_little_endian(self):
        import base64
        data = np.array([[10,3000,4020,23],[7,1,0,65535]])
        encoded = tracks.encode(data)
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(encoded),dtype='<u2'), data.flatten())
        with self.assertRaises(ValueError):
            tracks.encode(data+1)

    def test_hash_mismatch(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root = Path(temp).resolve()
            path = root/'原带/avoid_clear/trace.npz'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'corrupt')
            r = dict(kind='avoid_clear',plan='standard',source=str(path.relative_to(root)),trace='bad')
            with self.assertRaisesRegex(ValueError,'digest'):
                tracks.trial(root,r,[],[])
