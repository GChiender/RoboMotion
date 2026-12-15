import unittest
from PIL import Image
from s2r_visibility.edges import outcome

def panel(w=96,h=54,width=12,color=(44,44,44),side=0,y=None):
    im=Image.new('RGB',(w,h),(120,120,120))
    im.paste(color,(side,0,side+width,y or h))
    return im

class Visibility(unittest.TestCase):
    def test_dark(self):
        self.assertEqual(outcome(panel(),0),2)
    def test_position(self):
        self.assertEqual(outcome(panel(side=84),0),2)
        self.assertEqual(outcome(panel(side=2),0),0)
        self.assertEqual(outcome(panel(width=11),0),0)
    def test_content(self):
        self.assertEqual(outcome(panel(color=(0,0,45)),0),0)
        self.assertEqual(outcome(panel(y=43),0),0)
        self.assertEqual(outcome(panel(y=44),0),2)
        self.assertEqual(outcome(panel(h=50,y=40),0),0)
    def test_preserves(self):
        for code in (1,2):
            self.assertEqual(outcome(panel(),code),code)
            self.assertEqual(outcome(None,code),code)
        self.assertEqual(outcome(None,0),2)
        self.assertEqual(outcome(panel().convert('L'),0),2)
        self.assertEqual(outcome(panel(),True),2)
    def test_full(self):
        self.assertEqual(outcome(panel(1280,720,160),0),2)
        self.assertEqual(outcome(panel(1280,720,159),0),0)
        self.assertEqual(outcome(panel(99,54,12),0),0)
        self.assertEqual(outcome(panel(99,54,13),0),2)

class Flags(unittest.TestCase):
    def test_unknown(self):
        from s2r_visibility.edges import veto
        self.assertTrue(veto(2,dict(alarm=False)))
        self.assertFalse(veto(0,dict(alarm=False)))
        self.assertTrue(veto(0,dict(alarm=True)))
        self.assertTrue(veto(0,{}))
