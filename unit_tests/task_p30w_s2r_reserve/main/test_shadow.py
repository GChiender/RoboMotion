from PIL import Image
import unittest
from s2r_reserve.shadow import recognize
from s2r_jointloop.sight import image

class Shadow(unittest.TestCase):
    def make(self,n,level,end=54):
        im=image((0,0,0),None,0,False)
        im.paste((level,)*3,(0,0,n,end))
        return im

    def test_gray(self):
        self.assertEqual(recognize(self.make(12,74),0),2)
        self.assertEqual(recognize(self.make(11,74),0),0)
        self.assertEqual(recognize(self.make(12,90),0),0)

    def test_visible(self):
        self.assertEqual(recognize(self.make(18,60,43),0),0)
        self.assertEqual(recognize(self.make(18,60,44),0),2)
        for x in (1,2):
            self.assertEqual(recognize(self.make(24,50),x),x)
        im=self.make(0,0)
        im.paste((20,80,100),(84,0,96,54))
        self.assertEqual(recognize(im,0),0)
        im.paste((80,80,80),(84,0,96,54))
        self.assertEqual(recognize(im,0),2)

    def test_texture(self):
        im=self.make(22,70)
        for j in range(0,54,2):im.paste((50,50,50),(0,j,22,j+1))
        self.assertEqual(recognize(im,0),0)
        self.assertEqual(recognize(self.make(22,30),0),2)
