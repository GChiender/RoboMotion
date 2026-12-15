import unittest
from s2r_sentinel import camera_phase as c


class TestPhase(unittest.TestCase):
    def test_clock_independent_of_source(self):
        self.assertEqual(c.flags(0x12001), ('monotonic', 'SOE', 'none', False))
        self.assertEqual(c.flags(0x2009), ('monotonic', 'EOF', 'KEY', False))
        self.assertEqual(c.flags(0x10040), ('other', 'SOE', 'none', True))
        self.assertEqual(c.flags(0x22001)[1], 'other')

    def test_negative_and_last(self):
        self.assertEqual(c.residual([1, 8, 18], [7, 21, 27]), [-1, 3, None])

    def test_mismatch_rejected(self):
        for s, d in (([1, 2], [2]), ([1, 1], [2, 3]), ([1, 2], [3, 2]), ([1], [0])):
            with self.assertRaises(ValueError):
                c.residual(s, d)

    def test_headers(self):
        data = bytes.fromhex('ffd8ffe0000641564931ffe10008000000000000ffc0000b0802d0050001011100ffda0008010100003f0001ffd9')
        self.assertTrue(c.headers(data))
        for invalid in (data[:-1], data[1:], data.replace(b'AVI1', b'EXIF'),
                        data.replace(b'\xff\xc0', b'\xff\xc2'), data.replace(b'\x00\x06', b'\x00\x00')):
            with self.assertRaises(ValueError):
                c.headers(invalid)

    def test_index(self):
        index = dict(seq=3, camera='video0', idx=7, segment=1, v4l2_ns=2,
                     board_ns=12, dequeue_ns=3, host_ns=30, uncertainty_ns=4, sha256='x')
        raw = dict(sequence=3, v4l2_mono_ns=2, board_dequeue_mono_ns=5, board_unix_ns=12,
                   clock_offset_ns=10, host_rx_mono_ns=30, clock_uncertainty_ns=4)
        c.check_index(index, raw, 'video0', 1, 7, 'x')
        for key in index:
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.check_index({**index, key: None}, raw, 'video0', 1, 7, 'x')

class TestLuma(unittest.TestCase):
    def test_duplicate_pixels_different_app(self):
        from io import BytesIO
        from PIL import Image
        from s2r_sentinel.camera_pixels import luma

        def frame(value, size=(1280, 720)):
            blob = BytesIO()
            Image.new("RGB", size, (value,)*3).save(blob, "JPEG")
            return blob.getvalue()

        a = frame(33)
        b = a[:2] + b"\xff\xe1\x00\x06test" + a[2:]
        self.assertNotEqual(a, b)
        self.assertEqual(luma(a), luma(b))
        self.assertNotEqual(luma(a), luma(frame(220)))
        with self.assertRaises(ValueError):
            luma(frame(10, (480, 360)))

    def test_scope(self):
        import numpy as np
        series = np.arange(7) * 10_000_000
        rows = [dict(region=i % 3 and "main" or "before") for i in range(7)]
        all_frames, clean, main = list(c.stats("node", rows, series, series + 10_000_000))
        self.assertEqual((all_frames['links'], clean['links'], main['links']), (6, 5, 2))
        self.assertEqual(main['within_1ms'], 2)

class TestCadence(unittest.TestCase):
    def test_no_future(self):
        from s2r_sentinel.camera_cadence import residual_fit
        import numpy as np
        d = np.ones(50)
        p = np.arange(50)
        i = np.array([40])
        for lag, expected in ((0,1), (1,-38), (10,-29), (32,-7)):
            self.assertEqual(residual_fit(d,p,i,lag)[0],expected)
        with self.assertRaises(ValueError):
            residual_fit(d,p,i,-1)
