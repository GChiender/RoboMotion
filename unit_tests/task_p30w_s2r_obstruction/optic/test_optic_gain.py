import unittest
import numpy as np

from gain_trial import adjusted, other_maps
from s2r_obstruction.optic_run import panel
from test_optic_signal import frame


class GainTest(unittest.TestCase):
    def test_dim(self):
        for im,reading in [(frame(),'open'),(frame('red','horizontal'),'closed')]:
            self.assertEqual(reading,adjusted(np.rint(im*.38).astype(np.uint8))[0])

    def test_controls(self):
        for im in (frame(mark='solid'),frame('red'),np.zeros_like(frame())):
            self.assertEqual('unknown',adjusted(np.rint(im*.38).astype(np.uint8))[0])

    def test_lit(self):
        self.assertEqual(('open',1.),adjusted(frame()))

    def test_synthetic_split(self):
        a,b=list(panel()),list(other_maps())
        self.assertEqual(30,len(b))
        for k in ('family','site','shape','grid_cm'):
            self.assertEqual(60,len({r[k] for r,_,_ in a+b}))
