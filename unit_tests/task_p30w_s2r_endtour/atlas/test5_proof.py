import copy,unittest
from s2r_endtour.atlas_agent import issue
from s2r_endtour.atlas import Plan,interventions,remedy
from s2r_endtour.atlas_proof import certify,separates
class Proof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=dict(size=[8.,7.],start=[1.,1.],points=[[7.,6.],[7.,1.],[1.,6.]],boxes=[])
        plan=Plan(cls.s)
        best=plan.best()
        cls.params={}
        for mode,add in interventions(plan,best).items():
            q=best if mode=='normal' else remedy(plan,best,mode,add)[1]
            cls.params[mode]=dict(extra=add,result=q)
        cls.full=issue('F00','normal',cls.s,cls.params)
        cls.block=issue('F00','blocked',cls.s,cls.params)
        cls.trap=issue('F00','isolated',cls.s,cls.params)
    def check(self,data):
        certify(*data,self.s,self.params)
    def test_valid(self):
        for d in (self.full,self.block,self.trap):self.check(d)
    def test_event(self):
        for j,k,v in [(1,'effects','STOP'),(2,'receipt',0),(4,'action_id','wrong'),(1,'skill','inspect')]:
            row=copy.deepcopy(self.full)
            row[1][j][k]=v
            with self.assertRaises(ValueError):self.check(row)
    def test_missing(self):
        for n in (1,2,3):
            row=copy.deepcopy(self.full)
            row[n].pop()
            with self.assertRaises(ValueError):self.check(row)
    def test_collision(self):
        for k in ('x','u','margin','length'):
            row=copy.deepcopy(self.full)
            row[2][0][k]=0.
            with self.assertRaises(ValueError):self.check(row)
    def test_phantom(self):
        for k in ('home','visits','pending','outcome'):
            row=copy.deepcopy(self.trap)
            row[0][k]=self.full[0][k]
            with self.assertRaises(ValueError):self.check(row)
    def test_extra_receipt(self):
        row=copy.deepcopy(self.full)
        row[3].append(row[3][0])
        with self.assertRaises(ValueError):self.check(row)
    def test_wait(self):
        row=copy.deepcopy(self.block)
        fresh=[r for r in row[1] if r['phase']==1]
        fresh[-4]['range_ok']=0
        with self.assertRaises(ValueError):self.check(row)
    def test_wall(self):
        barrier=self.params['isolated']['extra'][-1]
        self.assertTrue(separates(self.s,barrier,2))
        self.assertFalse(separates(self.s,[4.,0.,4.1,4.,1.],2))
