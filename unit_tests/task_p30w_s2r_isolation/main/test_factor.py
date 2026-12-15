import unittest
from s2r_isolation.factor import design,intervals,select
class Factor(unittest.TestCase):
    def test_crossover(self):
        a=design()
        self.assertEqual(a,a[::-1])
        self.assertEqual(len(set(a[:4])),4)
        self.assertEqual(len(a),8)
    def test_window(self):
        ids,ts=intervals(list(range(8074)))
        self.assertEqual((len(ids),ids[0],ids[8],ids[-1]),(392,316,324,707))
        self.assertEqual(ts,list(range(-8,384)))
    def test_invalid(self):
        for t in [list(range(8073)),[1]*8074]:
            with self.assertRaises(ValueError):intervals(t)
    def test_worst(self):
        z=[dict(arm='serial',load=1,late=0,maximum=5,p95=2,changes=0),dict(arm='overlap',load=1,late=0,maximum=3,p95=2,changes=0)]
        a=z+[z[0],dict(z[1],late=1)]
        self.assertEqual(select(a),'serial')
        with self.assertRaises(ValueError):select(a[:-1])
        with self.assertRaises(ValueError):select([dict(x,changes=1) for x in a])
