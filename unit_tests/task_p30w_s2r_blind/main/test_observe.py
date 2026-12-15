import unittest
from PIL import Image
from s2r_blind.observe import classify
from s2r_jointloop.sight import image,interpret

def new():
    return image((0,0,0),None,0,False)

class PixelVeto(unittest.TestCase):
    def test_T1_pale_edge(self):
        p=new()
        p.paste((161,155,148),(0,0,16,54))
        self.assertEqual(interpret(p),0)
        self.assertEqual(classify(p,0),2)
    def test_T2_sides(self):
        for x in (0,84):
            for v in (12,60,120,215):
                p=new()
                p.paste((v,v,v),(x,0,x+12,54))
                self.assertEqual(classify(p,interpret(p)),2)
    def test_T3_thin(self):
        for n in (1,8,9,10,11,12):
            p=new()
            p.paste((85,75,66),(96-n,0,96,54))
            self.assertEqual(classify(p,0),0 if n<10 else 2)
    def test_T4_opening(self):
        p=new()
        p.paste((125,125,125),(0,0,14,26))
        self.assertEqual(classify(p,0),0)
    def test_T5_invalid(self):
        for p in (None,Image.new('RGB',(60,40)),Image.new('L',(96,54))):
            self.assertEqual(classify(p,0),2)
        for bad in (True,-1,None,3):
            self.assertEqual(classify(new(),bad),2)
    def test_T5_never_clear(self):
        for k in (1,2):
            p=new()
            p.paste((120,120,120),(0,0,20,54))
            self.assertEqual(classify(p,k),k)
    def test_color(self):
        p=image((0,0,0),(.82,0),0,False)
        self.assertEqual(classify(p,interpret(p)),1)
