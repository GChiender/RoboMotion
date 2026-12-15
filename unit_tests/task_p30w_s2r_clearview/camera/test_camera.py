import unittest
import numpy as np
from s2r_clearview.camera import MaskObserver,Observer

class PixelTest(unittest.TestCase):
    def setUp(self):
        self.ref=np.full((96,160,3),112,np.uint8)
        self.body=self.ref.copy()
        self.body[45:51,77:83]=[6,180,209]

    def test_A_marker_no_warning(self):
        self.assertEqual(Observer(self.ref).sample(0,self.body)['warning'],1)
        self.assertEqual(MaskObserver(self.ref).sample(0,self.body)['warning'],0)
    def test_A_other_colors(self):
        for color in ((185,21,35),(175,175,175)):
            im=self.body.copy()
            im[41:47,90:96]=color
            before=im.copy()
            self.assertEqual(MaskObserver(self.ref).sample(0,im)['warning'],1)
            np.testing.assert_array_equal(im,before)

    def test_A_invalid(self):
        det=MaskObserver(self.ref)
        det.sample(0,self.body)
        for ms,im in [(0,self.body),(50,self.body[:80]),(50,self.body.astype(np.int16))]:
            with self.assertRaises(ValueError):det.sample(ms,im)

from s2r_clearview.camera import index,arrival

class ClockTest(unittest.TestCase):
    def test_B_pose(self):
        self.assertEqual([index(i) for i in (20,39,40)],[0,0,1])
    def test_B_no_negative(self):
        for t in [-20,0,19,20.0,True]:
            with self.assertRaises(ValueError):index(t)
    def test_B_delivery(self):
        self.assertEqual([arrival(i) for i in (4000,4001,4019,4020)],[4080,4100,4100,4100])

from s2r_clearview.camera_score import intervals,timing

class ScoreTest(unittest.TestCase):
    def test_B_all_exposure_phases(self):
        for start in range(20,70):
            clock=list(range(start,start+20000,50))
            self.assertEqual(len(clock),400)
            self.assertLess(index(clock[-1]),1000)
            for t in clock:
                self.assertIn(t-(index(t)+1)*20,range(20))
                self.assertIn(arrival(t)-t,range(80,100))

    def test_B_exact_deadline(self):
        seq=[dict(state='alarm',exposure_ms=100,begin_ms=180)]
        self.assertEqual(timing(seq,100,900,680)['valid500'],1)
        self.assertEqual(timing(seq,100,900,679.5)['pre500'],0)
        self.assertEqual(timing(seq,101,900,680)['miss'],1)
        self.assertEqual(timing(seq,100,180,680)['miss'],1)
        seq.insert(0,dict(state='uncertain',exposure_ms=50,begin_ms=140))
        self.assertEqual(timing(seq,100,900,680)['valid500'],0)

    def test_B_reject_bad_labels_and_drops(self):
        votes=[(t,arrival(t),dict(quality='ok',warning=1)) for t in range(20,20020,50)]
        self.assertEqual(intervals(votes,-1)[0]['frames'],400)
        with self.assertRaises(ValueError):intervals(votes[1:],-1)
        votes[0][2]['quality']='uncertain'
        with self.assertRaises(ValueError):intervals(votes,-1)
