import unittest,cv2,numpy as np
from media import inspect_frame, bind

class Frame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ok,buf=cv2.imencode('.jpg',np.full((96,160),125,dtype=np.uint8))
        assert ok
        cls.img=buf.tobytes()
    def test_sizes(self):
        self.assertEqual(inspect_frame(self.img,0,len(self.img)),('ok',20,12))
        self.assertEqual(inspect_frame(self.img,len(self.img),0),('empty',0,0))
    def test_bounds(self):
        for a,b in [(-2,4),(1,-1),(0,len(self.img)+1)]:
            self.assertEqual(inspect_frame(self.img,a,b)[0],'bounds')
        self.assertEqual(inspect_frame(self.img,0,len(self.img)-1)[0],'markers')
        self.assertEqual(inspect_frame(b'\xff\xd8\xff\xd9',0,4)[0],'decode')
    def test_pair(self):
        x=dict(id=1,sid='B',rel='同步影像/video2/0000001.mjpg',category='video2')
        y=dict(id=0,sid='B',rel='同步影像/video2/0000001.jsonl',category='video2_time')
        self.assertEqual(len(bind([x,y])),1)
        with self.assertRaises(ValueError):bind([x,y,y])
        with self.assertRaises(ValueError):bind([x])
