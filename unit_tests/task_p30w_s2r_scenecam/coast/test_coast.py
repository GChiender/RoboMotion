import unittest
import numpy as np
from s2r_scenecam import coast_rule as c


class Conservative(unittest.TestCase):
    def test_axis_and_gain(self):
        old=np.array([1.,2.,3.]);measured=np.array([3.,4.,7.])
        for arm,expected in [('z25',[1,2,4]),('xyz50',[2,3,5]),('xy_first',[3,4,3]),('z_first',[1,2,7])]:
            np.testing.assert_array_equal(c.update(arm,old,measured),expected)
        np.testing.assert_array_equal(old,[1,2,3])
        with self.assertRaises(ValueError):c.update('xyz90',old,measured)
        with self.assertRaises(ValueError):c.update('z25',old,np.full(3,np.nan))

    def test_guard_and_fallback(self):
        cases=[dict(arm=k,mae=1-i*.1,worst_ratio=1.001 if i<4 else 1.009)
               for i,k in enumerate(['base','xyz25','z25','z50','xyz50'])]
        self.assertEqual(c.pick(cases),('z50','z50'))
        for r in cases[1:]:r['worst_ratio']=1.02
        self.assertEqual(c.pick(cases),('base','xyz50'))
        with self.assertRaises(ValueError):c.pick(cases[:-1])


class Scoring(unittest.TestCase):
    def test_weighted_and_split(self):
        from s2r_scenecam import coast_select as rank
        rows=[dict(sequence=s,observations=n,value=e) for s,n,e in
              [('CL2',2,1.),('CL3',3,3.),('CR1',1,2.),('CR2',4,0.)]]
        self.assertAlmostEqual(rank.pool(rows,'value'),np.sqrt(33/10))
        with self.assertRaises(ValueError):rank.pool(rows[:3]+[dict(rows[3],sequence='D12')],'value')
        with self.assertRaises(ValueError):rank.pool(rows+[rows[0]],'value')

    def test_candidate_branch_names(self):
        from s2r_scenecam.coast_run import setting
        self.assertEqual(setting('z25_first3'),('first3','z25'))
        self.assertEqual(setting('xyz50_delay5'),('delay5','xyz50'))
        self.assertEqual(setting('tape_first'),('first1',None))
        with self.assertRaises(ValueError):setting('z40')


class Attribution(unittest.TestCase):
    def test_weighted_decomposition(self):
        from s2r_scenecam.coast_analysis import contrast
        a=np.array([[1.,3.],[3.,5.],[2.,-2.]])
        b=a.copy();b[1]=[5.,5.];b[2]=0
        left=contrast(a,b,np.array([True,True,False]))
        right=contrast(a,b,np.array([False,False,True]))
        self.assertAlmostEqual(left['delta_mse'],8/3)
        self.assertAlmostEqual(right['delta_mse'],-4/3)
        self.assertAlmostEqual(left['cross'],2)
        self.assertAlmostEqual(left['delta_mse']+right['delta_mse'],np.mean(b*b-a*a))
        with self.assertRaises(ValueError):contrast(a,b,np.zeros(3,dtype=bool))
        with self.assertRaises(ValueError):contrast(a,b[:-1],np.ones(3,dtype=bool))

    def test_boundaries_once(self):
        from s2r_scenecam.coast_analysis import phases
        t=np.arange(1,11)*500_000_000
        windows=phases(t,np.array([0,10**9,4*10**9,5*10**9]),[('s','lead'),('a','active'),('a','rest')])
        self.assertEqual([(k,m.sum()) for _,k,m in windows],[('lead',1),('restart',2),('cruise',4),('rest',3)])
        with self.assertRaises(ValueError):phases(t,np.array([0,4*10**9]),[('a','lead')])


class Speeds(unittest.TestCase):
    def test_target_and_tracking_identity(self):
        from s2r_scenecam.coast_speeds import partition
        er=np.array([2.,1.]);old=np.array([1.,2.])
        cmd=np.array([0.,2.]);base=np.array([0.,0.])
        row=partition(er,old,cmd,base,4)
        self.assertAlmostEqual(row['delta_mse'],0.)
        self.assertAlmostEqual(row['command_part'],1.5)
        self.assertAlmostEqual(row['tracking_part'],-1.5)
        with self.assertRaises(ValueError):partition(er,old,cmd,base,1)
        with self.assertRaises(ValueError):partition(er,old,cmd[:1],base,2)
        with self.assertRaises(ValueError):partition(er,old,cmd,np.array([np.nan,1]),3)
