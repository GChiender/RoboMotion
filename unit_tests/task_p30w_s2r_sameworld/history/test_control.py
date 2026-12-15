from s2r_sameworld.history_control import fixed_shift,join
import unittest

def observation(k):
    return dict(camera='video'+str(k),seq=9000,reference=3699,jpeg=111,epoch=2,ref_epoch=1,
        method='whole',section='second',different=int(k==0),after=0,shift=17)

class Control(unittest.TestCase):
    def test_genuine_offset_prediction(self):
        self.assertEqual(fixed_shift(dict(first=0,last=5300,pairs=5301,new0=2,new2=15,epoch=1),3),34)
    def test_no_wrap_estimate_from_partial_turn(self):
        for v in [dict(first=1),dict(last=5299),dict(pairs=5302),dict(epoch=2),dict(new0=-1)]:
            with self.subTest(v=v):
                with self.assertRaises(ValueError):
                    fixed_shift(dict(dict(first=0,last=5300,pairs=5301,new0=2,new2=15,epoch=1),**v),3)
    def test_join(self):
        v=join(observation(0),observation(2))
        self.assertEqual((v['both'],v['neither'],v['residual'],v['any']),(0,0,0,1))
    def test_mixed_view(self):
        for v in [dict(camera='video0'),dict(seq=9001),dict(jpeg=110),dict(reference=3698),dict(epoch=3),dict(method='legacy')]:
            with self.subTest(v=v):
                with self.assertRaises(ValueError):join(observation(0),dict(observation(2),**v))
    def test_residual(self):
        v=join(observation(0),dict(observation(2),after=1,different=1))
        self.assertEqual((v['both'],v['residual']),(1,1))
