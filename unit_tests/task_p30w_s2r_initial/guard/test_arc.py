import unittest,math
from s2r_initial import guard_arc as a

class Arc(unittest.TestCase):
    def test_pairs(self):
        jobs=a.cases()
        self.assertEqual(len(jobs),128)
        for lhs,rhs in zip(jobs[::2],jobs[1::2]):
            for key in ('case','scene','start','model','heading','load','slope'):
                self.assertEqual(lhs[key],rhs[key])
            self.assertNotEqual(lhs['brake'],rhs['brake'])
            self.assertEqual(lhs['kind'],'arc')
    def test_stimulus(self):
        for j in a.cases()[::16]:
            route=a.g.route(j['scene'])[1]
            self.assertAlmostEqual(math.degrees(route[0][2]),j['heading'])
            self.assertNotEqual(j['load'],0)
            self.assertTrue(j['slope'])
