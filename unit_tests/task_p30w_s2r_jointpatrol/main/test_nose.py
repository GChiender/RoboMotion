import unittest
from s2r_jointpatrol.nose import assist
class TestBearing(unittest.TestCase):
    def test_target(self):
        self.assertAlmostEqual(assist(.22,[.08,.08],[.32,0],0,[0,0],[.15,-.115,-.01])[2],-.23)
    def test_restrictions(self):
        for xy,v in [([.24,.08],[.1,-.1,.04]),([.1,.044],[.1,-.1,.09]),([.1,.08],[0,0,.05])]:
            self.assertAlmostEqual(assist(.38,xy,[.32,0],0,[0,0],v)[2],v[2])
        self.assertEqual(assist(.38,[.10,-.09],[.32,0],0,[0,0],[.1,.1,.43])[2],.65)
        with self.assertRaises(ValueError):assist(.7,[.10,-.09],[.32,0],0,[0,0],[.1,.1,.43])
