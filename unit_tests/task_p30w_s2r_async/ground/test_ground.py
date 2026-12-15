import unittest,math
from s2r_async import ground as g

class Ground(unittest.TestCase):
    def test_gate(self):
        a=[(20*i,20*i-5,0.,.03,.04) for i in range(26)]
        self.assertTrue(g.good(a))
        self.assertFalse(g.good(a[1:]))
        for q in [(500,495,.03,.03,.03),(500,495,0.,0.,math.nan),(500,500,0.,0.,0.),(480,475,0.,0.,0.)]:
            self.assertFalse(g.good([*a[:-1],q]))
    def test_friction(self):
        self.assertEqual([g.mu(x) for x in (2.099,2.1,3.699,3.7)],[1.,.24,.24,1.])
    def test_holdout(self):
        rooms=g.rooms()
        self.assertEqual(set(rooms),{'P81','P82','P83','P84'})
        self.assertEqual(len(g.matrix(rooms)),80)
