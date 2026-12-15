import unittest
import numpy as np

from s2r_obstruction.optic import read_rgb


def frame(color='green', mark='vertical'):
    image = np.full((108,192,3),55,np.uint8)
    for at in [54,96,138]:
        image[40:68, at-14:at+14] = (18,206,39) if color=='green' else (205,27,24)
        if mark=='vertical':
            image[45:63,at-3:at+3]=240
        if mark=='horizontal':
            image[51:57,at-9:at+9]=240
    return image


class SignalTest(unittest.TestCase):
    def test_distinct(self):
        self.assertEqual('open',read_rgb(frame())['reading'])
        self.assertEqual('closed',read_rgb(frame('red','horizontal'))['reading'])

    def test_decoy(self):
        for im in [frame(mark='solid'),frame('red'),frame(mark='horizontal'),frame('red','none')]:
            self.assertEqual('unknown',read_rgb(im)['reading'])

    def test_conflict(self):
        image = frame()
        image[:,:96]=frame('red','horizontal')[:,:96]
        self.assertEqual('unknown',read_rgb(image)['reading'])

    def test_format(self):
        for image in [None,frame()[:,0],frame()/255,frame()[::2]]:
            self.assertEqual('unknown',read_rgb(image)['reading'])
