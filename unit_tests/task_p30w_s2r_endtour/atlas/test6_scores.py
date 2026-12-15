import unittest
from s2r_endtour.atlas_audit import groups,permutations_proof
from s2r_endtour.atlas import Plan
class Scores(unittest.TestCase):
    def test_duplicates(self):
        rows=[dict(site=k,mode='normal',n='1') for k in ('a','b')]
        self.assertEqual(len(groups(rows,('site','mode','n'))),2)
        with self.assertRaises(ValueError):groups(rows+rows[:1],('site','mode','n'))
    def test_false_optimum(self):
        scene=dict(size=[8.,7.],start=[1.,1.],points=[[7.,6.],[7.,1.],[1.,6.]],boxes=[])
        p=Plan(scene)
        best=p.best()
        proposals=[dict(site='A',mode='normal',order='-'.join(map(str,c['order'])),
                      connected=1,chosen=int(c==best),distance=c['distance']) for c in p.candidates]
        table=[dict(a=x,b=y,line=line) for (x,y),line in p.edges.items()]
        self.assertAlmostEqual(permutations_proof(scene,0,[1,2,3],table,proposals,best),22.)
        for corrupt in (proposals[:-1],proposals[:1]+proposals,
                       [dict(r,chosen=0) for r in proposals],
                       [dict(r,distance=1) for r in proposals]):
            with self.assertRaises(ValueError):permutations_proof(scene,0,[1,2,3],table,corrupt,best)
