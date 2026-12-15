import unittest
import numpy as np
from s2r_gapstudy.drive import window
from s2r_gapstudy.review import still
from s2r_gapstudy.worlds import signature
from s2r_unified.dispatch import evaluate
from s2r_unified.run import SITES

class Review(unittest.TestCase):
    def test_g7_min_length(self):
        with self.assertRaises(ValueError):window(np.array([[.2,0,0]]*9))
        self.assertEqual(window(np.array([[.2,.05,-.05]]*10)),5)
    def test_g8_speed(self):
        for speed in ((.11,0.,0.),(.15,.0501,0.),(.15,0.,-.0501)):
            with self.assertRaises(ValueError):window(np.array([speed]*10))
    def test_g9_recurrence(self):
        self.assertEqual(still([False]*25+[True]+[False]*26,25),(500,1))
    def test_g10_still(self):
        self.assertEqual(still([False]*25,25),(500,0))
    def test_g11_invariant(self):
        a={'size':[9,10],'boxes':[[1,1,3,4,1],[2,6,3,7,1]]}
        b={'size':[9,10],'boxes':[[5,1,7,4,1],[5,6,6,7,1]]}
        self.assertEqual(signature(a),signature(b))
        b['boxes'][1][2]+=1
        self.assertNotEqual(signature(a),signature(b))
    def test_g12_stop_first(self):
        seen=[]
        def trip(site):
            seen.append(site)
            return dict(site=site,device=False,qualified=0)
        r=evaluate('missing',list(SITES),trip)
        self.assertEqual((seen,r['pending'],r['state']),([SITES[0]],list(SITES[1:]),'REVIEW'))
        self.assertIs(r['authorized'],False)
    def test_g13_too_short(self):
        self.assertEqual(still([False,True,False],2),(None,0))
