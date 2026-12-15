from unittest import TestCase
from s2r_unified.guard import Evidence

def run(frames,armed=True,step=0,x=0,turn=0):
    g=Evidence()
    for i,f in enumerate(frames):
        g.put(6+i+step*(i>=3),100*i,x*i,0,turn*i,f,armed)
    return g

def side(s):return [(i,a) for i,a in enumerate(s)]

class EvidenceTests(TestCase):
    def test_01_static_ok(self):self.assertFalse(run(side('abcdef')).reject())
    def test_02_initial_single(self):self.assertTrue(run(side('abcddd'),False).reject())
    def test_03_repeat_six(self):self.assertEqual(run(side('aaaaaa')).alarm,2)
    def test_04_cycle_two(self):self.assertEqual(run(side('ababab')).alarm,2)
    def test_05_cycle_three(self):self.assertEqual(run(side('abcabc')).alarm,2)
    def test_06_not_global(self):self.assertEqual(run(zip('abcabc','abcdef')).alarm,1)
    def test_07_missing(self):self.assertTrue(run(side('abcdef'),step=1).reject())
    def test_08_recover_before(self):self.assertFalse(run(side('aaaaaabcdef'),False).reject())
    def test_09_latch(self):self.assertTrue(run(side('aaaaaabcdef')).reject())
    def test_10_gyro(self):self.assertEqual(run(side('aaa'),turn=.006).alarm,2)
    def test_11_position(self):self.assertEqual(run(side('aaa'),x=.0011).alarm,2)
    def test_12_threshold(self):self.assertEqual(run(side('aaa'),x=.001).alarm,0)
    def test_13_unordered(self):
        with self.assertRaises(ValueError):run(side('abcdef')).put(8,900,0,0,0,(1,2),True)
    def test_14_duplicate(self):
        g=run(side('abcab'))
        for _ in range(10):g.put(10,400,0,0,0,(4,'b'),True)
        self.assertTrue(g.reject())
    def test_15_before_only(self):self.assertEqual(run(side('aaaaaa'),False).alarm,0)
    def test_16_both(self):self.assertEqual(run(zip('aaaaaa','ababab')).alarm,3)
    def test_17_blind(self):self.assertEqual(run(side('abcdefgabcdefg')).alarm,0)
    def test_18_inconsistent(self):
        with self.assertRaises(ValueError):run(side('abcdef')).put(11,500,0,0,0,(4,'b'),True)
