import unittest

from s2r_unified.real_run import cv2, np
from s2r_gapstudy.real import Monitor, extract


def frame(seed, q):
    rng = np.random.default_rng(seed)
    img = rng.integers(32, 224, (720, 1280), dtype=np.uint8)
    ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
    assert ok
    return extract(enc.tobytes())


class Camera(unittest.TestCase):
    def test_reencoded(self):
        m = Monitor()
        answers = []
        for i,q in enumerate((75, 82, 91)):
            answers.append(m.add(i,(i,i),(frame(5,q),frame(i,q))))
        self.assertEqual(answers, [(False,False),(False,False),(True,False)])

class Quantization(unittest.TestCase):
    def test_budget(self):
        from s2r_gapstudy.real import COUNT, compatible
        self.assertEqual(COUNT,101760)
        self.assertFalse(compatible(-1))
        self.assertTrue(compatible(30))
        self.assertFalse(compatible(31))

    def test_touching(self):
        from s2r_gapstudy.real import Sketch, conflicts
        a = Sketch(np.array([1,1,1]),np.array([2,2,2]))
        b = Sketch(np.array([3,4,5]),np.array([2,3,2]))
        self.assertEqual(conflicts(a,b),1)
        self.assertEqual(conflicts(b,a),1)

    def test_shape(self):
        from s2r_gapstudy.real import COUNT
        result = frame(0,75)
        self.assertEqual(result.center.size,COUNT)
        self.assertEqual(result.step.shape,(8,8))

    def test_bad_jpeg(self):
        ok,jpeg=cv2.imencode('.jpg',np.zeros((180,320),np.uint8))
        self.assertTrue(ok)
        with self.assertRaises(ValueError):
            extract(jpeg.tobytes())

    def test_malformed_tail(self):
        ok,jpeg=cv2.imencode('.jpg',np.zeros((720,1280),np.uint8))
        self.assertTrue(ok)
        with self.assertRaises(ValueError):
            extract(jpeg.tobytes()[:-2])

    def test_different_encoder(self):
        # A new input image, not a cached thumbnail.
        m=Monitor()
        data=[frame(11+i,80+i) for i in range(8)]
        for i,x in enumerate(data):
            self.assertEqual(m.add(i,(i,i),(x,data[0])),(False,i>=2))

    def test_low_information(self):
        # Distinct flat pictures differing in a moving unsampled corner.
        m=Monitor()
        for i in range(3):
            raw=np.full((720,1280),130,np.uint8)
            raw[:8,i*24:i*24+8]=0
            ok,jpeg=cv2.imencode('.jpg',raw,[1,90])
            self.assertTrue(ok)
            a=extract(jpeg.tobytes())
            self.assertEqual(m.add(i,(i,i),(a,a)),(i>=2,)*2)


class Continuity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=frame(29,89)

    def test_sequence_jump(self):
        m=Monitor()
        for i,seq in enumerate((7,8,10,11,12)):
            self.assertEqual(m.add(seq,(i,i),(self.f,self.f)),(i>=4,)*2)

    def test_one_stamp_resets_both(self):
        for dt in (-1,0,150_000_000,150_000_001):
            m=Monitor()
            for i,y in enumerate((10,11,11+dt,12+dt,13+dt)):
                self.assertEqual(m.add(i,(i,y),(self.f,self.f)),(i>=4,)*2)

    def test_last_ns(self):
        m=Monitor()
        for i,ns in enumerate((1,2,150_000_001)):
            self.assertEqual(m.add(i,(i,ns),(self.f,self.f)),(i==2,)*2)

    def test_require_pair(self):
        m=Monitor()
        with self.assertRaises(ValueError):
            m.add(0,(0,),(self.f,))
