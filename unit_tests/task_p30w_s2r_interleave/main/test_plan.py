import unittest,itertools
from s2r_interleave.planner import choose,select_clock
class Plan(unittest.TestCase):
    pool=[('A','a','gpt',4),('B','a','hybrid',3),('C','b','hybrid',5),('D','c','gpt',8),('E','d','hybrid',5)]
    def test_optimum(self):
        for mins in range(1,29):
            for mandatory in [[],['A'],['C','B']]:
                feasible=[]
                for n in range(6):
                    for subset in itertools.combinations(self.pool,n):
                        ids=[s[0] for s in subset]
                        cost=sum(s[3] for s in subset)
                        if set(mandatory)<=set(ids) and cost<=mins:
                            feasible.append((-len({s[1] for s in subset}),-n,-len({s[2] for s in subset}),cost,ids))
                order=choose(self.pool,mins,mandatory)
                have=min(feasible)[-1] if feasible else []
                self.assertEqual(order,mandatory+[s for s in have if s not in mandatory] if have else [])
    def test_reject(self):
        for bad in [['A','A'],['Z'],['../x']]:
            with self.assertRaises(ValueError):choose(self.pool,12,bad)
        for mins in (-1,True,1.2,0):
            with self.assertRaises(ValueError):choose(self.pool,mins,[])
        with self.assertRaises(ValueError):choose(self.pool*2,12,[])
    def test_clock(self):
        self.assertEqual(select_clock({'overlap10':[-1,1],'overlap15':[2,0]}),'overlap15')
        self.assertIsNone(select_clock({'overlap10':[-1]}))
        with self.assertRaises(ValueError):select_clock({'live':[10]})
        with self.assertRaises(ValueError):select_clock({'overlap10':[]})
