from unittest import TestCase
from s2r_frameguard.dwell import Run
class LongRepeat(TestCase):
    def test_six(self):
        w=Run()
        self.assertEqual([w.update(True,i,(i,5)) for i in range(7)],[0]*5+[2,2])
    def test_norelease(self):
        w=Run()
        self.assertFalse(any(w.update(False,i,(1,1)) for i in range(30)))
        self.assertEqual([w.update(True,i,(1,1)) for i in range(30,36)],[0]*5+[3])
    def test_missing(self):
        w=Run()
        self.assertFalse(any(w.update(True,i,(5,i)) for i in [1,2,3,4,5,7,7,8,9]))
