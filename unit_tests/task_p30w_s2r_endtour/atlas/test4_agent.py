import unittest
from s2r_endtour.atlas import Plan,interventions,remedy,CASES
from s2r_endtour.atlas_agent import issue
class Agent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=dict(size=[8.,7.],start=[1.,1.],points=[[7.,6.],[7.,1.],[1.,6.]],boxes=[])
        plan=Plan(cls.s)
        best=plan.best()
        cls.params={}
        for mode,add in interventions(plan,best).items():
            q=best if mode=='normal' else remedy(plan,best,mode,add)[1]
            cls.params[mode]=dict(extra=add,result=q)
    def execute(self,mode):
        return issue('F00',mode,self.s,self.params)
    def test_normal(self):
        row,events,lines,visits=self.execute('normal')
        self.assertEqual([v['station'] for v in visits],[2,1,3])
        self.assertEqual(events[-1]['status'],'COMPLETED')
        self.assertEqual(row['outcome'],'complete')
        self.assertEqual(row['home'],1)
        self.assertAlmostEqual(row['distance'],22.)
    def test_denied(self):
        row,events,lines,visits=self.execute('reject')
        self.assertEqual(row['outcome'],'refused')
        self.assertEqual((visits,lines),([],[]))
        self.assertEqual([e['status'] for e in events],['HOLD','CANCELLED'])
    def test_isolated(self):
        row,events,lines,visits=self.execute('isolated')
        self.assertEqual(row['outcome'],'stopped')
        self.assertEqual(row['home'],0)
        self.assertEqual(len(visits),1)
        self.assertEqual(events[-1]['status'],'CANCELLED')
    def test_return(self):
        row,events,lines,visits=self.execute('blocked')
        self.assertEqual(row['outcome'],'returned')
        self.assertEqual(row['home'],1)
        self.assertEqual(len(visits),1)
        retry=[e for e in events if e['phase']==1]
        self.assertEqual([e['status'] for e in retry[:10]],['HOLD']*10)
        self.assertEqual(retry[-1]['status'],'COMPLETED')
        self.assertEqual(retry[-2]['skill'],'return_home')
        self.assertTrue(all('EXECUTE' not in e['effects'] for e in retry[:-2]))
    def test_replan(self):
        row,events,lines,visits=self.execute('detour')
        self.assertEqual(row['outcome'],'complete')
        self.assertEqual(len({v['station'] for v in visits}),3)
        self.assertGreater(row['distance'],22.)
        self.assertEqual(sum(e['status']=='CANCELLED' for e in events),1)
