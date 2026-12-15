import unittest
from s2r_frontier import page


class SealedResults(unittest.TestCase):
    def test_partial_rows(self):
        with self.assertRaises(ValueError):
            page.validate(dict(offline=True,part='新图',jobs=[]),[])

    def valid(self):
        jobs=[[f'F{i:02}',d,m] for i in range(1,33)
              for d,methods in [('sr9',['base','straight','raw100','sync100']),('fit1',['base','straight'])]
              for m in methods]
        plan=dict(offline=True,part='新图',jobs=jobs)
        return plan,[dict(site=s,model=d,method=m) for s,d,m in jobs]

    def test_six_per_layout(self):
        self.assertEqual(len(page.validate(*self.valid())),192)

    def test_repeat_last(self):
        plan,rows=self.valid()
        rows[-1]=rows[0]
        with self.assertRaises(ValueError):
            page.validate(plan,rows)

    def test_nonofficial_batch(self):
        plan,rows=self.valid()
        plan['part']='历史'
        with self.assertRaises(ValueError):
            page.validate(plan,rows)

    def test_unscheduled_method(self):
        plan,rows=self.valid()
        plan['jobs'][4][2]='raw100'
        rows[4]['method']='raw100'
        with self.assertRaises(ValueError):
            page.validate(plan,rows)

    def test_metadata_tamper(self):
        from pathlib import Path
        with self.assertRaisesRegex(ValueError,'digest'):
            page.read(Path(__file__).parent,'test_page.py','0'*64)

    def test_no_escape(self):
        from pathlib import Path
        with self.assertRaisesRegex(ValueError,'outside'):
            page.read(Path(__file__).parent,'../outside')

    def test_no_overwrite(self):
        from pathlib import Path
        with self.assertRaisesRegex(ValueError,'exists'):
            page.write(Path(__file__).parent,Path(__file__))

    def test_lower_bound_interior(self):
        import numpy as np
        s=dict(size=[9,8],boxes=[[3,3,4,4,2]])
        line=np.array([[2,2],[2,3],[2,3.5],[2,3.6]])
        gap,i=page.lower(s,line)
        self.assertAlmostEqual(gap,(1+2**.5-1)/2)
        self.assertEqual(i,1)

    def test_nearest_can_be_final(self):
        import numpy as np
        s=dict(size=[9,8],boxes=[])
        line=np.array([[1,1],[1.2,1.2],[.5,.5]])
        self.assertEqual(page.lower(s,line)[1],2)
