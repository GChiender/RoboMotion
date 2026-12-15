import unittest
from s2r_drift import yaw as y,yaw_select as select

class Selection(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(set(y.FIT+y.grid())),76)
        self.assertEqual(len([r for r in y.grid() if int(r[0][1:])>=85]),24)
    def test_selection(self):
        rows=[dict(mode=m,strict=1,minimum=1.,area=.15)for m in y.MODES for _ in range(2)]
        rows[0].update(strict=0,minimum=3.)
        rows[5]['minimum']=.90
        self.assertEqual(select.choose(rows),'firm')
        rows[5].update(minimum=1.,area=.10)
        self.assertEqual(select.choose(rows),'ease')
        with self.assertRaises(ValueError):select.choose(rows[:-1])
