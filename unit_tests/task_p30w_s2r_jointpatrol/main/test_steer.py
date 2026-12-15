from math import pi
import unittest
from s2r_jointpatrol.steer import correct

class SteeringTest(unittest.TestCase):
    def test_short_leg(self):
        v=correct([.25,-.061],[.31,0],0,[0,0],[.15,0,.04])
        self.assertAlmostEqual(v[1],.0345)
        self.assertEqual([v[0],v[2]],[.15,.04])
    def test_static_long_or_low_error(self):
        u=[.10,0,.11]
        for cmd in ([0,0,0],[0,0,.60],[-.1,0,.2],[.11,-.08,0]):
            self.assertIs(correct([.23,-.07],[.32,0],0,[0,0],cmd),cmd)
        for v in ((.5,-.065),(.31,-.061),(.22,-.045),(.06,-.07)):
            self.assertIs(correct(v,[.32,0],0,[0,0],u),u)
        self.assertIs(correct([.23,-.063],[.32,0],0,[-.1,0],u),u)
    def test_rotated(self):
        u=correct([-.07,.20],[0,.3],pi/2,[0,0],[.15,-.03,.02])
        self.assertAlmostEqual(u[1],-.115*(.10-.024)/.12)
    def test_bad(self):
        with self.assertRaises(ValueError):correct([0,0],[.3,0],float('nan'),[0,0],[.1,0,.2])
